"""Unit tests and env-gated end-to-end tests for the pi-agent benchmark harness.

Fast offline unit tests run in regular pytest. End-to-end runs remain opt-in:

- ``LLAMA_HANDLER_BENCH=1``    -> ``test_benchmark_harness_smoke``
  (stub pi, local fixture repo, minimal turns, no venv, no metrics: exercises
  setup, the RPC driver, state probes, and summary writing — fast, offline).
- ``LLAMA_HANDLER_BENCH=live`` -> also ``test_benchmark_live``: a full real
  benchmark run (real pi, full clone, real turns, windowed metrics). Long —
  hours — and requires ``pi`` on PATH (or ``PI_BIN``) plus a running engine.

Run directly instead of pytest:
``uv run python tests/benchmark/run_benchmark.py [flags]``
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from benchmark import (  # noqa: E402
    artifacts,
    config,
    metrics_bench,
    pi_runner,
    prompts,
    review_pipeline,
    run_benchmark,
)
from llama_handler.metrics import MetricRecord  # noqa: E402

BENCH_ENV = os.environ.get("LLAMA_HANDLER_BENCH", "")


def _init_local_fixture_repo(repo_dir: Path, tag: str = "7.6.0") -> Path:
    """Create a tiny local git repository tagged at `tag` for offline tests."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    for cmd in (
        ["git", "init", "-b", "main"],
        ["git", "config", "user.name", "fixture"],
        ["git", "config", "user.email", "fixture@example.invalid"],
        ["git", "config", "commit.gpgsign", "false"],
        ["git", "config", "tag.gpgsign", "false"],
    ):
        subprocess.run(cmd, cwd=repo_dir, check=True, capture_output=True)
    (repo_dir / "README.md").write_text("# fixture\n", encoding="utf-8")
    (repo_dir / ".gitignore").write_text("TASKS.md\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "tag", tag], cwd=repo_dir, check=True, capture_output=True)
    return repo_dir


# ---------------------------------------------------------------------------
# Fast offline unit tests (always run)
# ---------------------------------------------------------------------------


def test_probe_workspace_ignores_fenced_blocks_and_substeps(tmp_path: Path) -> None:
    tasks = """\
# TASKS.md
Status: in-progress

## Phase 1
- [x] **T1.1** Baseline analysis
  - [ ] Tests should still be ignored as sub-step
  - [x] Type check noted
- [ ] `T2.1` Fix parser bug
  - [ ] Track edge cases
- [ ] T2.2 Stuck item (BLOCKED)

```markdown
# TASKS.md
Status: done
- [ ] T9.1 Example open task inside code fence
- [ ] T9.2 Example blocked task (BLOCKED)
```
"""
    (tmp_path / "TASKS.md").write_text(tasks, encoding="utf-8")
    state = run_benchmark.probe_workspace("code", tmp_path)
    assert state["tasks_total"] == 3
    assert state["tasks_done"] == 1
    assert state["tasks_open"] == 2
    assert state["blocked"] == 1
    assert state["tasks_open_unblocked"] == 1
    assert state["status_done"] is False


def test_probe_workspace_pdf_magic_header(tmp_path: Path) -> None:
    (tmp_path / "review.pdf").write_text("not a pdf error log\n", encoding="utf-8")
    assert run_benchmark.probe_workspace("text", tmp_path)["pdf_ok"] is False
    (tmp_path / "review.pdf").write_bytes(b"%PDF-1.7\n% ok\n")
    assert run_benchmark.probe_workspace("text", tmp_path)["pdf_ok"] is True


def test_choose_next_handles_early_summary_and_blocked_tasks() -> None:
    early_summary = {
        "tasks_total": 4,
        "tasks_done": 1,
        "tasks_open": 3,
        "tasks_open_unblocked": 3,
        "blocked": 0,
        "summary_ok": True,
    }
    nxt, phase = run_benchmark._choose_next("code", early_summary, {"initial"}, "pytest")
    assert phase == "continuation"
    assert nxt is not None

    all_blocked_with_summary = {
        "tasks_total": 4,
        "tasks_done": 3,
        "tasks_open": 1,
        "tasks_open_unblocked": 0,
        "blocked": 1,
        "summary_ok": True,
    }
    assert run_benchmark._choose_next("code", all_blocked_with_summary, {"initial"}, "pytest") == (None, None)


def test_apply_cli_min_context_expanduser_validation_and_repo_name() -> None:
    parser = run_benchmark._build_parser()
    args = parser.parse_args(
        [
            "--min-context",
            "42000",
            "--workspace-root",
            "~/bench-ws",
            "--metrics-dir",
            "~/bench-metrics",
            "--paper",
            "~/paper.pdf",
            "--base-url",
            "http://127.0.0.1:8080/",
        ]
    )
    opts = run_benchmark._apply_cli(config.BenchmarkOptions(), args)
    assert opts.min_context_tokens == 42_000
    assert opts.workspace_root == Path("~/bench-ws").expanduser()
    assert opts.metrics_dir == Path("~/bench-metrics").expanduser()
    assert opts.paper == Path("~/paper.pdf").expanduser()
    assert opts.base_url == "http://127.0.0.1:8080"

    assert config.repo_name_from_url("https://github.com/RDFLib/rdflib.git") == "rdflib"
    assert config.repo_name_from_url("git@github.com:RDFLib/rdflib.git") == "rdflib"
    assert config.repo_name_from_url("git@host:rdflib.git") == "rdflib"

    with pytest.raises(SystemExit):
        run_benchmark._apply_cli(config.BenchmarkOptions(), parser.parse_args(["--max-turns", "0"]))
    with pytest.raises(SystemExit):
        run_benchmark._apply_cli(config.BenchmarkOptions(), parser.parse_args(["--min-context", "-1"]))
    with pytest.raises(SystemExit):
        run_benchmark._apply_cli(config.BenchmarkOptions(), parser.parse_args(["--shallow", "0"]))


def test_pi_rpc_client_large_line_and_out_of_order_settled(tmp_path: Path) -> None:
    """Verify buffered JSONL reader handles large lines and pre-ack `agent_settled`."""
    peer = tmp_path / "peer.py"
    peer.write_text(
        """\
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    rid = req["id"]
    if req["type"] == "prompt":
        # Emit a large event (~200 KB) and agent_settled BEFORE the prompt ack.
        sys.stdout.write(json.dumps({"type": "message_end", "blob": "x" * 200_000}) + "\\n")
        sys.stdout.write(json.dumps({"type": "extension_error", "error": "minor warn"}) + "\\n")
        sys.stdout.write(json.dumps({"type": "agent_settled", "aborted": False}) + "\\n")
        sys.stdout.write(
            json.dumps({"id": rid, "type": "response", "command": "prompt", "success": True}) + "\\n"
        )
        sys.stdout.flush()
    elif req["type"] == "get_session_stats":
        payload = {
            "id": rid, "type": "response", "success": True,
            "data": {"contextUsage": {"tokens": 12345}},
        }
        sys.stdout.write(json.dumps(payload) + "\\n")
        sys.stdout.flush()
""",
        encoding="utf-8",
    )
    transcript = tmp_path / "transcript.jsonl"
    stderr_log = tmp_path / "stderr.log"
    client = pi_runner.PiRpcClient(
        [sys.executable, str(peer)],
        cwd=tmp_path,
        env=dict(os.environ),
        transcript=transcript,
        stderr_log=stderr_log,
        turn_timeout_s=10.0,
        verbose=False,
    )
    client.start()
    try:
        res = client.send_prompt("hello", timeout=10.0)
        assert res.settled is True
        assert res.aborted is False
        assert res.events == 3
        assert any("minor warn" in e for e in res.errors)
        assert client.get_context_tokens() == 12_345
    finally:
        client.close()
    assert client._reader is None
    assert run_benchmark._count_lines(transcript) == 5


def test_detect_engine_prefers_running_container_auth_and_https_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_urls: list[tuple[str, str | None]] = []

    monkeypatch.setenv("RADIANCE_API_KEY", "secret-token")
    monkeypatch.setattr(
        pi_runner,
        "detect_live_engine",
        lambda host, port, api_key=None: (
            "llama" if (host, port, api_key) == ("example.test", 443, "secret-token") else None
        ),
    )

    def fake_get_json(url: str, timeout: float, *, api_key: str | None = None):
        del timeout
        seen_urls.append((url, api_key))
        if url.endswith("/v1/models"):
            return {"data": [{"id": "qwen-test", "max_model_len": 131_072}]}
        raise OSError("no /props")

    monkeypatch.setattr(pi_runner, "_get_json", fake_get_json)
    monkeypatch.setattr(
        pi_runner,
        "container_info",
        lambda name: (
            {"State": {"Running": name == "llama-vulkan"}} if name in {"llama-rocm", "llama-vulkan"} else None
        ),
    )

    info = pi_runner.detect_engine("https://example.test")
    assert info.engine == "llama"
    assert info.base_url == "https://example.test:443"
    assert info.target == "llama-vulkan"
    assert info.container == "llama-vulkan"
    assert info.model_id == "qwen-test"
    assert info.context_window == 131_072
    assert seen_urls[0] == ("https://example.test:443/v1/models", "secret-token")


def test_setup_agent_dir_api_key_permissions_and_max_tokens_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RADIANCE_API_KEY", "top-secret-key")
    ext_src = Path(__file__).resolve().parent / "benchmark" / "subagent_ext"
    agent_dir = tmp_path / "agent-dir"
    pi_runner.setup_agent_dir(
        agent_dir,
        base_url="http://127.0.0.1:8080",
        model_id="small-ctx-model",
        context_window=4096,
        subagent_ext_src=ext_src,
    )
    models_path = agent_dir / "models.json"
    data = json.loads(models_path.read_text(encoding="utf-8"))
    provider = data["providers"]["bench"]
    assert provider["apiKey"] == "top-secret-key"
    assert provider["models"][0]["maxTokens"] == 4096
    assert stat.S_IMODE(models_path.stat().st_mode) == 0o600


def test_setup_workspaces_git_branches_and_effective_test_cmd(tmp_path: Path) -> None:
    fixture = _init_local_fixture_repo(tmp_path / "origin-repo")
    cs = config.CONFIG_SETS[0]
    opts = config.BenchmarkOptions(
        repo=str(fixture),
        repo_ref="7.6.0",
        skip_venv=True,
        paper=tmp_path / "missing-paper.pdf",
    )
    ws_code = tmp_path / "code-ws"
    ws_code.mkdir()
    repo, _warns = run_benchmark.setup_code_workspace(opts, ws_code, cs)
    head = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    assert head == "bench/integration"
    assert (repo / "TASKS.md").is_file()
    # Stub TASKS.md must not include the example fenced code block from TASKS_FORMAT_SPEC.
    assert "T1.2 ... (BLOCKED)" not in (repo / "TASKS.md").read_text(encoding="utf-8")
    assert str(ws_code / "wt") in (repo / "AGENTS.md").read_text(encoding="utf-8")

    # Simulate a prepared .venv and confirm relative default test_cmd resolves to absolute.
    (repo / ".venv" / "bin").mkdir(parents=True)
    resolved_cmd = run_benchmark._effective_test_cmd(repo, opts)
    assert resolved_cmd.startswith(str((repo / ".venv" / "bin" / "python").resolve()))

    # Text workspace also starts on bench/integration and mentions bench/integration in AGENTS.md.
    ws_text = tmp_path / "text-ws"
    ws_text.mkdir()
    text_repo, text_warns = run_benchmark.setup_text_workspace(opts, ws_text, cs)
    text_head = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=text_repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert text_head == "bench/integration"
    assert "bench/integration" in (text_repo / "AGENTS.md").read_text(encoding="utf-8")
    assert any("paper not found" in w for w in text_warns)


def test_run_one_test_survives_systemexit_from_metrics_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        run_benchmark,
        "_load_master_config",
        lambda: None,
    )
    monkeypatch.setattr(
        run_benchmark,
        "collect_window_metrics",
        lambda **_kwargs: (_ for _ in ()).throw(SystemExit(1)),
    )
    opts = config.BenchmarkOptions(
        stub_pi=True,
        skip_metrics=False,
        max_turns=3,
        paper=tmp_path / "none.pdf",
        workspace_root=tmp_path / "ws",
        metrics_dir=tmp_path / "metrics",
        quiet=True,
    )
    engine = pi_runner.EngineInfo(
        engine="radiance",
        target="radiance",
        container="radiance",
        model_id="stub-model",
        context_window=200_000,
        base_url="http://127.0.0.1:8080",
    )
    entry = run_benchmark.run_one_test(
        test="text",
        cs_name="p4",
        opts=opts,
        engine=engine,
        agent_dir=tmp_path / "agent-dir",
        session_dir=tmp_path / "sessions",
        root=tmp_path / "run",
        output_dir=tmp_path / "out",
        model_id="stub-model",
        log=lambda _m: None,
    )
    assert entry["status"] == "ok-with-warnings"
    assert entry["metrics"] is None
    assert any("metrics collection failed" in w for w in entry["warnings"])
    assert Path(entry["workspace"]).parts[-2:] == ("p4", "text")
    assert entry["export_dir"] is not None
    assert Path(entry["export_dir"]).parent.name == "benchmark"
    assert Path(entry["export_dir"]).name.endswith("-text")
    assert entry["referee_assessment"] is not None
    assert Path(entry["referee_assessment"]).is_file()


def test_multi_config_set_isolates_workspaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _init_local_fixture_repo(tmp_path / "origin-repo")
    two_sets = (
        config.ConfigSet(name="p2", parallelism=2, max_tasks=4),
        config.ConfigSet(name="p4", parallelism=4, max_tasks=8),
    )
    monkeypatch.setattr(config, "CONFIG_SETS", two_sets)
    monkeypatch.setattr(run_benchmark, "CONFIG_SETS", two_sets)
    monkeypatch.setattr(
        pi_runner,
        "detect_engine",
        lambda _url: (_ for _ in ()).throw(SystemExit(1)),
    )
    rc = run_benchmark.main(
        [
            "--stub-pi",
            "--skip-venv",
            "--skip-metrics",
            "--repo",
            str(fixture),
            "--repo-ref",
            "7.6.0",
            "--paper",
            str(tmp_path / "missing.pdf"),
            "--max-turns",
            "3",
            "--workspace-root",
            str(tmp_path / "ws"),
            "--output-dir",
            str(tmp_path / "out"),
            "--metrics-dir",
            str(tmp_path / "metrics"),
            "--skip-referee",
            "--quiet",
        ]
    )
    assert rc == 0
    summaries = list((tmp_path / "metrics" / "benchmark").glob("run-summary-*.json"))
    assert len(summaries) == 1
    data = json.loads(summaries[0].read_text(encoding="utf-8"))
    workspaces = [t["workspace"] for t in data["tests"]]
    assert len(workspaces) == 4
    assert len(set(workspaces)) == 4


def test_metrics_bench_window_validation_and_error_row_sorting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="invalid metrics window"):
        metrics_bench.collect_window_metrics(
            target="radiance",
            start_utc=now,
            end_utc=now - timedelta(minutes=1),
            tag="bad",
            metrics_dir=tmp_path,
        )

    # Verify error row with only started_at_utc sorts chronologically among request rows.
    rec_err = MetricRecord(
        collected_at_utc=now,
        engine="radiance",
        target="radiance",
        container_name="radiance",
        container_id="cid",
        record_type="error",
        request_id="req-err",
        started_at_utc=now - timedelta(seconds=30),
        stopped_at_utc=None,
    )
    rec_early = MetricRecord(
        collected_at_utc=now,
        engine="radiance",
        target="radiance",
        container_name="radiance",
        container_id="cid",
        record_type="request",
        request_id="req-1",
        started_at_utc=now - timedelta(seconds=50),
        stopped_at_utc=now - timedelta(seconds=40),
    )
    rec_late = MetricRecord(
        collected_at_utc=now,
        engine="radiance",
        target="radiance",
        container_name="radiance",
        container_id="cid",
        record_type="request",
        request_id="req-2",
        started_at_utc=now - timedelta(seconds=20),
        stopped_at_utc=now - timedelta(seconds=10),
    )
    captured: list[MetricRecord] = []

    import llama_handler.metrics as lh_metrics

    monkeypatch.setattr(lh_metrics, "_require_pyarrow", lambda: (None, None))
    monkeypatch.setattr(metrics_bench, "container_info", lambda _name: {"Id": "cid"})
    monkeypatch.setattr(metrics_bench, "get_runtime", lambda: "podman")
    monkeypatch.setattr(metrics_bench, "detect_hardware", lambda _o: None)
    monkeypatch.setattr(metrics_bench, "detect_cpu_info", lambda: None)
    monkeypatch.setattr(
        metrics_bench,
        "extract_container_meta",
        lambda target, info, runtime: type(
            "Meta", (), {"engine": "radiance", "container_name": "radiance"}
        )(),
    )
    monkeypatch.setattr(metrics_bench, "fetch_container_logs", lambda _name, runtime: [])
    monkeypatch.setattr(
        metrics_bench,
        "parse_radiance_logs",
        lambda *_a, **_kw: [rec_late, rec_err, rec_early],
    )
    monkeypatch.setattr(metrics_bench, "compute_request_overlaps", lambda _recs: None)
    monkeypatch.setattr(metrics_bench, "build_config_snapshot", lambda **_kw: ("hash1", {"ok": True}))
    monkeypatch.setattr(metrics_bench, "save_config_snapshot", lambda d, h, s: d / f"{h}.yaml")
    monkeypatch.setattr(
        metrics_bench,
        "write_metrics_parquet",
        lambda recs, output_path, config_snapshots: captured.extend(recs) or output_path,
    )

    out_path, total, reqs, errs, _cfg = metrics_bench.collect_window_metrics(
        target="radiance",
        start_utc=now - timedelta(minutes=1),
        end_utc=now,
        tag="benchmark-code-p4",
        metrics_dir=tmp_path,
        now_utc=now,
    )
    assert out_path.name.startswith("inference_metrics_benchmark-code-p4_")
    assert (total, reqs, errs) == (3, 2, 1)
    assert [r.request_id for r in captured] == ["req-1", "req-err", "req-2"]


def test_preamble_tex_and_chapter_writer_tools() -> None:
    assert "automark" in review_pipeline.PREAMBLE_TEX
    assert review_pipeline.PREAMBLE_TEX.count(r"\pagemark") == 1
    assert "edit" in prompts.AGENT_DEFS["chapter-writer.md"]


def test_export_text_artifacts_copies_pdf_and_markdowns_skips_source_and_scaffolding(tmp_path: Path) -> None:
    workdir = tmp_path / "workspace"
    (workdir / "chapters").mkdir(parents=True)
    (workdir / "handoff").mkdir(parents=True)
    (workdir / ".git").mkdir(parents=True)
    (workdir / "paper.pdf").write_bytes(b"%PDF-1.4\n% source paper\n")
    (workdir / "review.pdf").write_bytes(b"%PDF-1.7\n% compiled review\n")
    (workdir / "main.md").write_text("# Main Review\n", encoding="utf-8")
    (workdir / "chapters" / "ch1.md").write_text("# Chapter 1\n", encoding="utf-8")
    (workdir / "TASKS.md").write_text("# TASKS\n", encoding="utf-8")
    (workdir / "BENCHMARK_SUMMARY.md").write_text("# Summary\n", encoding="utf-8")
    (workdir / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")
    (workdir / "handoff" / "HANDOFF_TEMPLATE.md").write_text("# Template\n", encoding="utf-8")
    (workdir / ".git" / "ignored.md").write_text("hidden\n", encoding="utf-8")

    export_dir = artifacts.make_export_dir(tmp_path / "out", test="text", timestamp="20261213T214500Z")
    assert export_dir == tmp_path / "out" / "benchmark" / "20261213T214500Z-text"
    exported = artifacts.export_text_artifacts(workdir, export_dir)
    assert set(exported) == {"BENCHMARK_SUMMARY.md", "TASKS.md", "chapters/ch1.md", "main.md", "review.pdf"}
    assert not (export_dir / "paper.pdf").exists()
    assert not (export_dir / "AGENTS.md").exists()
    assert not (export_dir / "handoff" / "HANDOFF_TEMPLATE.md").exists()
    assert (export_dir / "review.pdf").read_bytes().startswith(b"%PDF-1.7")


def test_export_code_artifacts_extracts_handoffs_and_raw_assessments(tmp_path: Path) -> None:
    workdir = tmp_path / "repo"
    (workdir / "handoff").mkdir(parents=True)
    (workdir / "handoff" / "HANDOFF_TEMPLATE.md").write_text("# Template\n", encoding="utf-8")
    (workdir / "handoff" / "t2-1.md").write_text("# Workspace Handoff T2.1\n", encoding="utf-8")
    (workdir / "TASKS.md").write_text("# TASKS\n", encoding="utf-8")
    (workdir / "BENCHMARK_SUMMARY.md").write_text("# Summary\n", encoding="utf-8")

    # Transcript contains a worker dispatch, a duplicate message_end for the same call_id
    # (must be deduplicated), and a reviewer dispatch with Good/Bad raw assessments.
    transcript = tmp_path / "transcript.jsonl"
    ts_iso = "2026-12-13T21:46:10Z"
    worker_details = {
        "mode": "single",
        "isError": False,
        "results": [
            {
                "agent": "worker",
                "status": "completed",
                "model": "qwen4",
                "task": "# Handoff T2.1\nFix edge case in parser.",
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "STATUS: DONE\nFixed edge case and added test."}
                        ],
                    }
                ],
                "stderr": "",
                "usage": {"turns": 2, "input": 3000, "output": 450},
            }
        ],
    }
    reviewer_details = {
        "mode": "single",
        "isError": False,
        "results": [
            {
                "agent": "reviewer",
                "status": "completed",
                "model": "qwen4",
                "task": "Review T2.1 diff in worktree.",
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "VERDICT: REWORK\n"
                                    "**Good:** Clean test.\n"
                                    "**Bad:** 1. Off-by-one at parser.py:42."
                                ),
                            }
                        ],
                    }
                ],
                "stderr": "",
                "usage": {"turns": 1, "input": 2000, "output": 300},
            }
        ],
    }
    lines = [
        json.dumps(
            {
                "type": "tool_execution_end",
                "toolName": "subagent",
                "toolCallId": "call-1",
                "timestamp": ts_iso,
                "result": {"content": [], "details": worker_details},
            }
        ),
        json.dumps(
            {
                "type": "message_end",
                "message": {
                    "role": "toolResult",
                    "toolName": "subagent",
                    "toolCallId": "call-1",
                    "timestamp": ts_iso,
                    "details": worker_details,
                },
            }
        ),
        json.dumps(
            {
                "type": "tool_execution_end",
                "toolName": "subagent",
                "toolCallId": "call-2",
                "timestamp": "2026-12-13T21:47:05Z",
                "result": {"content": [], "details": reviewer_details},
            }
        ),
    ]
    transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")

    export_dir = artifacts.make_export_dir(tmp_path / "out", test="code", timestamp="20261213T214500Z")
    assert export_dir == tmp_path / "out" / "benchmark" / "20261213T214500Z-coding"
    exported = artifacts.export_code_artifacts(
        workdir, transcript, export_dir, default_timestamp="20261213T214500Z"
    )
    assert "20261213T214610Z-handoff-orchestrator-to-worker.md" in exported
    assert "20261213T214610Z-handoff-worker-to-orchestrator.md" in exported
    assert "20261213T214705Z-handoff-orchestrator-to-reviewer.md" in exported
    assert "20261213T214705Z-handoff-reviewer-to-orchestrator.md" in exported
    # Duplicate call-1 must NOT produce a `-2` duplicate file.
    assert "20261213T214610Z-handoff-orchestrator-to-worker-2.md" not in exported
    assert any(name.endswith("-handoff-workspace-to-t2-1.md") for name in exported)
    assert "TASKS.md" in exported and "BENCHMARK_SUMMARY.md" in exported

    rev_text = (export_dir / "20261213T214705Z-handoff-reviewer-to-orchestrator.md").read_text(
        encoding="utf-8"
    )
    assert "VERDICT: REWORK" in rev_text
    assert "**Good:** Clean test." in rev_text
    assert "**Bad:** 1. Off-by-one at parser.py:42." in rev_text


def test_referee_build_cmd_read_only_and_fresh_context_stub(tmp_path: Path) -> None:
    opts = config.BenchmarkOptions(pi_bin="pi", quiet=True)
    cmd = pi_runner.build_pi_cmd(
        opts,
        agent_dir=tmp_path / "agent",
        session_dir=tmp_path / "ref-sess",
        run_name="bench-referee-code-p4",
        model_id="qwen4",
        tools=pi_runner.READ_ONLY_TOOLS,
    )
    assert "--tools" in cmd
    tools_val = cmd[cmd.index("--tools") + 1]
    assert "edit" not in tools_val.split(",")
    assert "write" not in tools_val.split(",")
    assert "read" in tools_val.split(",")

    # End-to-end referee execution with stub_pi writes REFEREE_ASSESSMENT.md in export_dir.
    export_dir = tmp_path / "20261213T214500Z-benchmark-text"
    export_dir.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    workdir = ws / "workspace"
    workdir.mkdir()
    stub_path = Path(__file__).resolve().parent / "benchmark" / "stub_pi.py"
    ref_path = artifacts.run_referee_assessment(
        test="text",
        cs=config.CONFIG_SETS[0],
        opts=opts,
        agent_dir=tmp_path / "agent",
        ws=ws,
        workdir=workdir,
        export_dir=export_dir,
        model_id="stub-model",
        effective_test_cmd="pytest",
        stub_path=stub_path,
        log=lambda _m: None,
    )
    assert ref_path == export_dir / "REFEREE_ASSESSMENT.md"
    assert ref_path.is_file()
    assert "Referee Assessment" in ref_path.read_text(encoding="utf-8")
    assert (ws / "referee-transcript.jsonl").is_file()


# ---------------------------------------------------------------------------
# Env-gated end-to-end benchmark tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not BENCH_ENV,
    reason="benchmark suite: set LLAMA_HANDLER_BENCH=1 (stub smoke) or =live (full run)",
)
def test_benchmark_harness_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub-pi plumbing run of both tests: setup, RPC loop, probes, summary (offline)."""
    fixture = _init_local_fixture_repo(tmp_path / "fixture-repo")
    # Defer the stub's summary so the verify/finalize phases are exercised too.
    monkeypatch.setenv("BENCH_STUB_DEFER_SUMMARY", "1")
    args = [
        "--stub-pi",
        "--skip-venv",
        "--skip-metrics",
        "--repo",
        str(fixture),
        "--repo-ref",
        "7.6.0",
        "--shallow",
        "1",
        "--max-turns",
        "5",
        "--workspace-root",
        str(tmp_path / "ws"),
        "--output-dir",
        str(tmp_path / "out"),
        "--metrics-dir",
        str(tmp_path / "metrics"),
        "--clean",
    ]
    rc = run_benchmark.main(args)
    assert rc == 0, "stub smoke run reported failure (see output above)"
    summary_copies = list((tmp_path / "metrics" / "benchmark").glob("run-summary-*.json"))
    assert summary_copies, "run summary was not kept alongside metrics"

    coding_dirs = list((tmp_path / "out" / "benchmark").glob("*-coding"))
    text_dirs = list((tmp_path / "out" / "benchmark").glob("*-text"))
    assert len(coding_dirs) == 1
    assert len(text_dirs) == 1
    assert (coding_dirs[0] / "REFEREE_ASSESSMENT.md").is_file()
    assert list(coding_dirs[0].glob("*-handoff-orchestrator-to-worker.md"))
    assert list(coding_dirs[0].glob("*-handoff-reviewer-to-orchestrator.md"))
    assert (text_dirs[0] / "review.pdf").is_file()
    assert (text_dirs[0] / "main.md").is_file()
    assert (text_dirs[0] / "REFEREE_ASSESSMENT.md").is_file()


@pytest.mark.skipif(
    not BENCH_ENV,
    reason="benchmark suite: set LLAMA_HANDLER_BENCH=1 (stub smoke) or =live (full run)",
)
def test_benchmark_live() -> None:
    """Full real benchmark run (both tests, all config sets). Opt-in: =live."""
    if BENCH_ENV != "live":
        pytest.skip("full benchmark run: set LLAMA_HANDLER_BENCH=live")
    if not os.environ.get("PI_BIN") and shutil.which("pi") is None:
        pytest.skip("pi binary not on PATH (install pi or set PI_BIN)")
    rc = run_benchmark.main([])
    assert rc == 0, "live benchmark run reported failure (see run-summary.json)"
