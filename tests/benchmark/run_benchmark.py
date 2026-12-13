#!/usr/bin/env python3
"""Benchmark orchestrator for the pi-agent harness.

Runs the benchmark tests (``code``: senior-developer repository improvement,
``text``: paper review + PDF) for each selected config set, in sequence:
one config set at a time, ``code`` before ``text``, one pi session per test.

For each test it: prepares an isolated workspace (git clone / git init +
fixtures), starts pi headless in RPC mode against the local engine, drives
state-aware turns until the mission completes (or ``--max-turns``), collects
windowed engine metrics into ``<metrics_dir>/benchmark/``, records advisory
post-checks, and writes ``run-summary.json``.

Usage (from the repo root):

    uv run python tests/benchmark/run_benchmark.py                  # real run
    uv run python tests/benchmark/run_benchmark.py --stub-pi --skip-venv --shallow 1 \\
        --max-turns 3 --clean                                       # plumbing smoke
    uv run python tests/benchmark/run_benchmark.py --metrics-selftest
    uv run python tests/benchmark/run_benchmark.py --pdf-selftest
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_TESTS_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_TESTS_DIR, _REPO_ROOT, _REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmark import artifacts, pi_runner, prompts, review_pipeline  # noqa: E402
from benchmark.config import (  # noqa: E402
    CONFIG_SETS,
    TESTS_ORDER,
    BenchmarkOptions,
    ConfigSet,
    config_set_by_name,
    repo_name_from_url,
)
from benchmark.metrics_bench import collect_window_metrics  # noqa: E402
from benchmark.pi_runner import PiRpcClient, PiRpcError  # noqa: E402
from llama_handler.common import DEFAULT_METRICS_DIR, die  # noqa: E402

_FENCED_BLOCK_RE = re.compile(r"(?ms)^[ \t]*(```|~~~)[^\n]*\n.*?^[ \t]*\1[ \t]*$")
_UNCLOSED_FENCE_RE = re.compile(r"(?ms)^[ \t]*(?:```|~~~)[^\n]*\n.*\Z")
TASKS_RE = re.compile(r"^\s*-\s*\[( |x|X)\]\s+[*`]*(T\d[^\s*`:]*)", re.MULTILINE)
STATUS_DONE_RE = re.compile(r"^Status:\s*done\s*$", re.MULTILINE)


def _strip_fenced_blocks(text: str) -> str:
    """Remove fenced markdown code blocks so example checkboxes are never parsed."""
    return _UNCLOSED_FENCE_RE.sub("", _FENCED_BLOCK_RE.sub("", text))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=False)  # noqa: S603


def _git_checked(args: list[str], cwd: Path, action: str) -> None:
    proc = _git(args, cwd)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[-300:]
        raise RuntimeError(f"git {action} failed (rc={proc.returncode}): {detail}")


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)  # noqa: S603


def _is_valid_pdf(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("rb") as fh:
            return fh.read(5) == b"%PDF-"
    except OSError:
        return False


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8", errors="replace") as fh:
        return sum(1 for _ in fh)


def _effective_test_cmd(repo: Path, opts: BenchmarkOptions) -> str:
    """Resolve the default relative `.venv/...` command to an absolute path for subagent worktrees."""
    if opts.test_cmd.startswith(".venv/") and (repo / ".venv").is_dir():
        parts = shlex.split(opts.test_cmd)
        if parts and parts[0].startswith(".venv/"):
            parts[0] = str((repo / parts[0]).resolve())
            return shlex.join(parts)
    return opts.test_cmd


# ---------------------------------------------------------------------------
# Workspace state probing (advisory post-checks + turn-loop steering)
# ---------------------------------------------------------------------------


def probe_workspace(test: str, repo: Path) -> dict[str, Any]:
    """Inspect TASKS.md + git + artifacts in a repo/workspace dir; tolerates missing files."""

    state: dict[str, Any] = {
        "tasks_total": 0,
        "tasks_done": 0,
        "tasks_open": 0,
        "tasks_open_unblocked": 0,
        "blocked": 0,
        "status_done": False,
        "worktrees": 0,
        "commits": 0,
        "branches": 0,
        "handoffs": 0,
        "chapters": 0,
        "pdf_ok": False,
        "summary_ok": False,
    }
    tasks_md = repo / "TASKS.md"
    if tasks_md.is_file():
        try:
            text = tasks_md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        text = _strip_fenced_blocks(text)
        for m in TASKS_RE.finditer(text):
            mark, _tid = m.group(1), m.group(2)
            state["tasks_total"] += 1
            if mark.lower() == "x":
                state["tasks_done"] += 1
            else:
                state["tasks_open"] += 1
                # Find the task's line extent to check for a BLOCKED marker.
                line_start = text.rfind("\n", 0, m.start()) + 1
                line_end = text.find("\n", m.end())
                line = text[line_start : line_end if line_end != -1 else len(text)]
                if "(BLOCKED)" in line.upper():
                    state["blocked"] += 1
                else:
                    state["tasks_open_unblocked"] += 1
        state["status_done"] = bool(STATUS_DONE_RE.search(text))

    if (repo / ".git").exists():
        wt = _git(["worktree", "list", "--porcelain"], repo)
        if wt.returncode == 0:
            # Any extra worktree beyond the main checkout counts (AGENTS.md
            # mandates /tmp worktrees; the count is advisory either way).
            entries = sum(1 for line in wt.stdout.splitlines() if line.startswith("worktree "))
            state["worktrees"] = max(0, entries - 1)
        revs = _git(["rev-list", "--count", "bench/base..HEAD"], repo)
        if revs.returncode == 0 and revs.stdout.strip().isdigit():
            state["commits"] = int(revs.stdout.strip())
        brs = _git(["branch", "--format=%(refname:short)"], repo)
        if brs.returncode == 0:
            state["branches"] = sum(1 for b in brs.stdout.splitlines() if b.strip().startswith("bench/"))

    handoff_dir = repo / "handoff"
    if handoff_dir.is_dir():
        state["handoffs"] = sum(1 for p in handoff_dir.glob("*.md") if p.name != "HANDOFF_TEMPLATE.md")
    if test == "text":
        chapters_dir = repo / "chapters"
        if chapters_dir.is_dir():
            state["chapters"] = sum(1 for _ in chapters_dir.glob("*.md"))
        pdf = repo / "review.pdf"
        state["pdf_ok"] = _is_valid_pdf(pdf)
    summary = repo / "BENCHMARK_SUMMARY.md"
    state["summary_ok"] = summary.is_file() and summary.stat().st_size > 0
    return state


def _choose_next(
    test: str, state: dict[str, Any], sent: set[str], test_cmd: str
) -> tuple[str | None, str | None]:
    """Pick the next turn prompt from observed state; `(None, None)` = mission complete."""
    if state["summary_ok"] and state["tasks_open_unblocked"] == 0:
        return None, None
    if state["tasks_total"] == 0:
        if "nudge" not in sent:
            return prompts.nudge_prompt(test), "nudge"
        return None, None
    if state["tasks_open_unblocked"] > 0:
        if test == "code":
            return prompts.continuation_prompt_code(state), "continuation"
        return prompts.continuation_prompt_text(state), "continuation"
    if "verify" not in sent:
        return (
            prompts.verify_prompt_code(state, test_cmd)
            if test == "code"
            else prompts.verify_prompt_text(state)
        ), "verify"
    if "finalize" not in sent:
        return (
            prompts.finalize_prompt_code() if test == "code" else prompts.finalize_prompt_text()
        ), "finalize"
    return None, None


# ---------------------------------------------------------------------------
# Workspace setup
# ---------------------------------------------------------------------------


def _write_fixtures(
    test: str,
    repo: Path,
    cs: ConfigSet,
    opts: BenchmarkOptions,
    *,
    worktree_root: str,
    test_cmd: str | None = None,
) -> None:
    (repo / "handoff").mkdir(parents=True, exist_ok=True)
    (repo / "handoff" / "HANDOFF_TEMPLATE.md").write_text(prompts.HANDOFF_TEMPLATE, encoding="utf-8")
    if test == "code":
        repo_name = repo_name_from_url(opts.repo)
        (repo / "AGENTS.md").write_text(
            prompts.agents_md_code(
                cs, opts.repo_ref, repo_name, test_cmd or opts.test_cmd, worktree_root=worktree_root
            ),
            encoding="utf-8",
        )
        (repo / "TASKS.md").write_text(
            prompts.tasks_md_stub_code(cs, opts.repo_ref, repo_name), encoding="utf-8"
        )
    else:
        paper_name = Path(opts.paper).name
        (repo / "AGENTS.md").write_text(
            prompts.agents_md_review(cs, paper_name, worktree_root=worktree_root), encoding="utf-8"
        )
        (repo / "TASKS.md").write_text(prompts.tasks_md_stub_text(cs, paper_name), encoding="utf-8")


def _exclude_git_path(repo: Path, pattern: str) -> None:
    exclude = repo / ".git" / "info" / "exclude"
    if not exclude.parent.is_dir():
        return
    existing = exclude.read_text(encoding="utf-8", errors="replace") if exclude.is_file() else ""
    if pattern not in existing.splitlines():
        prefix = "\n" if existing and not existing.endswith("\n") else ""
        exclude.write_text(f"{existing}{prefix}{pattern}\n", encoding="utf-8")


def setup_code_workspace(opts: BenchmarkOptions, ws: Path, cs: ConfigSet) -> tuple[Path, list[str]]:
    """Clone the target repo, create bench/base + bench/integration, build venv, write fixtures."""
    warnings: list[str] = []
    repo = ws / "repo"
    clone_cmd = ["git", "clone", "--branch", opts.repo_ref]
    if opts.shallow:
        clone_cmd += ["--depth", str(opts.shallow)]
    clone_cmd += [opts.repo, str(repo)]
    proc = _run(clone_cmd, ws)
    if proc.returncode != 0:
        raise RuntimeError(f"git clone failed (rc={proc.returncode}): {proc.stderr.strip()[-500:]}")
    _git_checked(["config", "user.name", "pi-agent benchmark"], repo, "config user.name")
    _git_checked(["config", "user.email", "benchmark@llama-handler.local"], repo, "config user.email")
    _git_checked(["config", "commit.gpgsign", "false"], repo, "config commit.gpgsign")
    _git_checked(["config", "tag.gpgsign", "false"], repo, "config tag.gpgsign")
    _git_checked(["checkout", "-b", "bench/base"], repo, "create bench/base")

    if not opts.skip_venv:
        if shutil.which("uv") is None:
            warnings.append("uv not on PATH: skipped .venv creation; the agent cannot run the test suite")
        elif not (repo / "pyproject.toml").exists() and not (repo / "setup.py").exists():
            warnings.append(
                "no pyproject.toml/setup.py: skipped .venv + dependency install "
                "(pass --test-cmd if the suite needs a prepared environment)"
            )
        else:
            _exclude_git_path(repo, ".venv/")
            venv = _run(["uv", "venv", "--python", opts.python_version, str(repo / ".venv")], ws)
            if venv.returncode != 0:
                warnings.append(f"uv venv failed: {venv.stderr.strip()[-300:]}")
            else:
                py = str(repo / ".venv" / "bin" / "python")
                # Python test stack: rdflib's declared deps (poetry group; uv ignores
                # those for extras) double as a sane default for any Python repo.
                inst = _run(
                    [
                        "uv",
                        "pip",
                        "install",
                        "--python",
                        py,
                        "-e",
                        ".",
                        "pytest>=7.1.3,<9",
                        "pytest-cov>=4,<6",
                        "coverage[toml]>=7",
                    ],
                    repo,
                )
                if inst.returncode != 0:
                    warnings.append(f"dependency install failed: {inst.stderr.strip()[-300:]}")
    else:
        warnings.append("--skip-venv: no .venv created (smoke mode)")

    effective_test_cmd = _effective_test_cmd(repo, opts)
    _write_fixtures(
        "code",
        repo,
        cs,
        opts,
        worktree_root=str(ws / "wt"),
        test_cmd=effective_test_cmd,
    )
    _git_checked(["add", "-f", "AGENTS.md", "TASKS.md", "handoff"], repo, "stage scaffolding")
    _git_checked(
        ["commit", "-m", "benchmark scaffolding: AGENTS.md, TASKS.md, handoff template"],
        repo,
        "commit scaffolding",
    )
    _git_checked(["checkout", "-b", "bench/integration"], repo, "checkout bench/integration")
    return repo, warnings


def setup_text_workspace(opts: BenchmarkOptions, ws: Path, cs: ConfigSet) -> tuple[Path, list[str]]:
    """git init the review workspace, drop in paper + fixtures, commit scaffolding."""
    warnings: list[str] = []
    repo = ws / "workspace"
    repo.mkdir(parents=True, exist_ok=True)
    _git_checked(["init", "-b", "bench/base"], repo, "init")
    _git_checked(["config", "user.name", "pi-agent benchmark"], repo, "config user.name")
    _git_checked(["config", "user.email", "benchmark@llama-handler.local"], repo, "config user.email")
    _git_checked(["config", "commit.gpgsign", "false"], repo, "config commit.gpgsign")
    _git_checked(["config", "tag.gpgsign", "false"], repo, "config tag.gpgsign")

    missing_pdf_tools = review_pipeline.preflight()
    if missing_pdf_tools:
        warnings.append("PDF pipeline preflight: " + "; ".join(missing_pdf_tools))

    paper_src = Path(opts.paper).expanduser()
    if paper_src.is_file():
        shutil.copy2(paper_src, repo / "paper.pdf")
        if shutil.which("pdftotext") is not None:
            pt = _run(["pdftotext", str(repo / "paper.pdf"), str(repo / "paper.txt")], repo)
            if pt.returncode != 0:
                warnings.append(f"pdftotext failed: {pt.stderr.strip()[-300:]}")
        else:
            warnings.append("pdftotext not on PATH: paper.txt not generated")
    else:
        warnings.append(f"paper not found at {paper_src}: text test will lack source material")

    review_pipeline.write_starter_files(repo)
    _write_fixtures("text", repo, cs, opts, worktree_root=str(ws / "wt"))
    _git_checked(["add", "-A"], repo, "stage scaffolding")
    _git_checked(
        ["commit", "-m", "benchmark scaffolding: paper, AGENTS.md, TASKS.md, handoff template, pipeline"],
        repo,
        "commit scaffolding",
    )
    _git_checked(["checkout", "-b", "bench/integration"], repo, "checkout bench/integration")
    return repo, warnings


# ---------------------------------------------------------------------------
# Single test run
# ---------------------------------------------------------------------------


def run_one_test(
    *,
    test: str,
    cs_name: str,
    opts: BenchmarkOptions,
    engine: pi_runner.EngineInfo | None,
    agent_dir: Path,
    session_dir: Path,
    root: Path,
    output_dir: Path,
    model_id: str,
    log,
) -> dict[str, Any]:
    cs = config_set_by_name(cs_name)
    ws = root / cs_name / test
    ws.mkdir(parents=True, exist_ok=True)
    entry: dict[str, Any] = {
        "test": test,
        "config_set": cs_name,
        "status": "failed",
        "warnings": [],
        "turns": [],
    }
    log(f"[{test}/{cs_name}] workspace setup")

    try:
        if test == "code":
            workdir, warns = setup_code_workspace(opts, ws, cs)
        else:
            workdir, warns = setup_text_workspace(opts, ws, cs)
        entry["warnings"].extend(warns)
        for w in warns:
            log(f"[{test}/{cs_name}] warning: {w}")
    except (RuntimeError, OSError) as exc:
        entry["warnings"].append(str(exc))
        log(f"[{test}/{cs_name}] SETUP FAILED: {exc}")
        return entry

    stub_path = Path(__file__).resolve().parent / "stub_pi.py" if opts.stub_pi else None
    cmd = pi_runner.build_pi_cmd(
        opts,
        agent_dir=agent_dir,
        session_dir=session_dir,
        run_name=f"bench-{test}-{cs_name}",
        model_id=model_id,
        stub_pi_path=stub_path,
    )
    env = pi_runner.pi_env(agent_dir, cs)
    env["BENCH_TEST"] = test
    if os.environ.get("BENCH_STUB_DEFER_SUMMARY"):
        env["BENCH_STUB_DEFER_SUMMARY"] = os.environ["BENCH_STUB_DEFER_SUMMARY"]
    client = PiRpcClient(
        cmd,
        cwd=workdir,
        env=env,
        transcript=ws / "transcript.jsonl",
        stderr_log=ws / "stderr.log",
        turn_timeout_s=opts.turn_timeout_s,
        verbose=not opts.quiet,
    )

    effective_test_cmd = _effective_test_cmd(workdir, opts) if test == "code" else opts.test_cmd
    start_utc = _utcnow()
    max_context = 0
    sent: set[str] = set()
    if opts.stub_pi:
        prompt = prompts.stub_initial_prompt(test)
    elif test == "code":
        prompt = prompts.initial_prompt_code(
            cs, opts.repo_ref, repo_name_from_url(opts.repo), effective_test_cmd
        )
    else:
        prompt = prompts.initial_prompt_text(cs, Path(opts.paper).name)
    sent.add("initial")

    try:
        client.start()
    except (OSError, PiRpcError) as exc:
        entry["warnings"].append(f"pi start failed: {exc}")
        log(f"[{test}/{cs_name}] pi start failed: {exc}")
        client.close()
        return entry

    try:
        client.set_auto_compaction(False)
        entry["status"] = "ok"
        turn_no = 0
        while turn_no < opts.max_turns:
            t0 = time.monotonic()
            try:
                result = client.send_prompt(prompt, timeout=opts.turn_timeout_s)
            except PiRpcError as exc:
                entry["status"] = "failed"
                entry["warnings"].append(f"turn {turn_no + 1} RPC error: {exc}")
                log(f"[{test}/{cs_name}] turn {turn_no + 1} RPC error: {exc}")
                break
            turn_no += 1
            ctx = client.get_context_tokens()
            max_context = max(max_context, ctx or 0)
            rec = {
                "turn": turn_no,
                "settled": result.settled,
                "aborted": result.aborted,
                "events": result.events,
                "errors": result.errors,
                "context_tokens": ctx,
                "duration_s": round(time.monotonic() - t0, 1),
            }
            entry["turns"].append(rec)
            for err in result.errors:
                entry["warnings"].append(f"turn {turn_no}: {err}")
            if not result.settled:
                entry["status"] = "failed"
                log(f"[{test}/{cs_name}] turn {turn_no} did not settle; aborting and stopping")
                client.abort()
                break
            log(f"[{test}/{cs_name}] turn {turn_no} settled (ctx={ctx})")

            state = probe_workspace(test, workdir)
            if state["summary_ok"] and state["tasks_open_unblocked"] == 0:
                log(f"[{test}/{cs_name}] mission complete after turn {turn_no}")
                break
            nxt, phase = _choose_next(test, state, sent, effective_test_cmd)
            if nxt is None:
                log(f"[{test}/{cs_name}] no further work indicated; stopping after turn {turn_no}")
                break
            sent.add(phase or "unknown")
            prompt = nxt
            log(f"[{test}/{cs_name}] sending phase '{phase}'")
    finally:
        client.close()

    end_utc = _utcnow()
    entry["start_utc"] = start_utc.isoformat()
    entry["end_utc"] = end_utc.isoformat()
    entry["duration_s"] = round((end_utc - start_utc).total_seconds(), 1)
    entry["max_context_tokens"] = max_context
    entry["context_target_met"] = max_context >= opts.min_context_tokens
    entry["workspace"] = str(ws)

    # Windowed metrics for exactly this test's wall-clock window.
    if opts.skip_metrics:
        entry["metrics"] = None
    elif engine is None or engine.target is None:
        entry["metrics"] = None
        entry["warnings"].append("metrics skipped: engine/container not available")
    else:
        try:
            cfg = _load_master_config()
            path, rows, req, err, cfg_file = collect_window_metrics(
                target=engine.target,
                start_utc=start_utc,
                end_utc=end_utc,
                tag=f"benchmark-{test}-{cs_name}",
                metrics_dir=opts.metrics_dir,
                master_config=cfg,
            )
            entry["metrics"] = {
                "path": str(path),
                "rows": rows,
                "request_rows": req,
                "error_rows": err,
                "config_file": str(cfg_file) if cfg_file else None,
            }
            log(f"[{test}/{cs_name}] metrics: {path} ({rows} rows, {req} requests)")
        except (Exception, SystemExit) as exc:  # noqa: BLE001 — metrics failure must not lose the run
            entry["metrics"] = None
            entry["warnings"].append(f"metrics collection failed: {exc}")
            log(f"[{test}/{cs_name}] metrics collection failed: {exc}")

    final_state = probe_workspace(test, workdir)
    transcript = ws / "transcript.jsonl"
    entry["post_checks"] = {
        **final_state,
        "transcript_lines": _count_lines(transcript),
        "stderr_bytes": (ws / "stderr.log").stat().st_size if (ws / "stderr.log").is_file() else 0,
    }

    # Export deliverables into `<output_dir>/benchmark/<TIMESTAMP>-{text|coding}/`.
    test_stamp = start_utc.strftime("%Y%m%dT%H%M%SZ")
    export_dir: Path | None = None
    try:
        export_dir = artifacts.make_export_dir(output_dir, test=test, timestamp=test_stamp)
        if test == "text":
            exported = artifacts.export_text_artifacts(workdir, export_dir)
        else:
            exported = artifacts.export_code_artifacts(
                workdir, transcript, export_dir, default_timestamp=test_stamp
            )
        entry["export_dir"] = str(export_dir)
        entry["exported_files"] = exported
        log(f"[{test}/{cs_name}] exported {len(exported)} artifact(s) -> {export_dir}")
    except (OSError, RuntimeError) as exc:
        entry["export_dir"] = str(export_dir) if export_dir else None
        entry["exported_files"] = []
        entry["warnings"].append(f"artifact export failed: {exc}")
        log(f"[{test}/{cs_name}] artifact export failed: {exc}")

    # Fresh-context referee assessment (runs AFTER end_utc so benchmark metrics stay pure).
    entry["referee_assessment"] = None
    if not opts.skip_referee and export_dir is not None:
        try:
            ref_path = artifacts.run_referee_assessment(
                test=test,
                cs=cs,
                opts=opts,
                agent_dir=agent_dir,
                ws=ws,
                workdir=workdir,
                export_dir=export_dir,
                model_id=model_id,
                effective_test_cmd=effective_test_cmd,
                stub_path=stub_path,
                log=log,
            )
            entry["referee_assessment"] = str(ref_path) if ref_path else None
        except (Exception, SystemExit) as exc:  # noqa: BLE001 — referee failure must not lose the run
            entry["warnings"].append(f"referee assessment failed: {exc}")
            log(f"[{test}/{cs_name}] referee assessment failed: {exc}")

    if entry["status"] == "ok" and entry["warnings"]:
        entry["status"] = "ok-with-warnings"
    return entry


def _load_master_config():
    try:
        from llama_handler.config import load_master_config

        return load_master_config()
    except (Exception, SystemExit):  # noqa: BLE001 — missing/broken user config must not block a run
        return None


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------


def run_metrics_selftest(opts: BenchmarkOptions) -> int:
    engine = pi_runner.detect_engine(opts.base_url)
    if engine.target is None:
        die("metrics self-test: engine reachable but no managed container exists")
    end = _utcnow()
    start = end - timedelta(hours=1)
    path, rows, req, err, cfg_file = collect_window_metrics(
        target=engine.target,
        start_utc=start,
        end_utc=end,
        tag="benchmark-selftest",
        metrics_dir=opts.metrics_dir,
        master_config=_load_master_config(),
    )
    print(f"metrics self-test OK: {path}")
    print(f"  window: last hour | rows={rows} requests={req} errors={err}")
    print(f"  config snapshot: {cfg_file}")
    return 0


def run_pdf_selftest(opts: BenchmarkOptions) -> int:
    ws = opts.workspace_root.expanduser() / "pdf-selftest"
    ws.mkdir(parents=True, exist_ok=True)
    ok, detail = review_pipeline.selftest(ws)
    print(f"pdf self-test: {'OK' if ok else 'FAILED'} — {detail}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# CLI + main
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="pi-agent benchmark harness (see docs/benchmark.md)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--test",
        nargs="+",
        choices=list(TESTS_ORDER),
        default=None,
        help="tests to run, in order (default: code text)",
    )
    p.add_argument("--config-set", nargs="+", default=None, help="config set names (default: all)")
    p.add_argument("--pi-bin", default=None, help="pi executable (default: $PI_BIN or 'pi')")
    p.add_argument(
        "--base-url", default=None, help="engine base URL (default: $BENCH_BASE_URL or http://127.0.0.1:8080)"
    )
    p.add_argument("--model", default=None, help="model id (default: $BENCH_MODEL or first served)")
    p.add_argument("--repo", default=None, help="code-test repo URL")
    p.add_argument("--repo-ref", default=None, help="code-test repo ref (default: $BENCH_REPO_REF or 7.6.0)")
    p.add_argument("--shallow", type=int, default=None, help="clone depth (smoke runs)")
    p.add_argument("--paper", default=None, help="paper PDF for the text test")
    p.add_argument(
        "--test-cmd",
        default=None,
        help="code-test suite command (default: $BENCH_TEST_CMD or .venv/bin/python -m pytest)",
    )
    p.add_argument(
        "--workspace-root", default=None, help="workspace root (default: $BENCH_WORKSPACE or /tmp/lh-bench)"
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help=(
            "base directory where benchmark/TIMESTAMP-{text,coding} folders are dropped "
            "(default: $BENCH_OUTPUT_DIR or cwd)"
        ),
    )
    p.add_argument(
        "--metrics-dir",
        default=None,
        help="metrics dir (default: $BENCH_METRICS_DIR or llama-handler default)",
    )
    p.add_argument(
        "--min-context",
        type=int,
        default=None,
        help="context token target (default: $BENCH_MIN_CONTEXT or 150000)",
    )
    p.add_argument("--max-turns", type=int, default=12, help="max RPC turns per test (default: 12)")
    p.add_argument(
        "--turn-timeout", type=float, default=4 * 3600.0, help="per-turn timeout seconds (default: 4h)"
    )
    p.add_argument("--python-version", default="3.14", help="python version for the code-test venv")
    p.add_argument(
        "--stub-pi", action="store_true", help="use tests/benchmark/stub_pi.py instead of real pi (smoke)"
    )
    p.add_argument("--skip-venv", action="store_true", help="skip .venv creation for the code test (smoke)")
    p.add_argument("--skip-metrics", action="store_true", help="skip windowed metrics collection")
    p.add_argument(
        "--skip-referee", action="store_true", help="skip the post-run fresh-context referee assessment"
    )
    p.add_argument(
        "--metrics-selftest", action="store_true", help="collect a last-hour metrics window and exit"
    )
    p.add_argument("--pdf-selftest", action="store_true", help="verify the pandoc/KOMA pipeline and exit")
    p.add_argument("--clean", action="store_true", help="delete workspaces after the run (summary is kept)")
    p.add_argument("--quiet", action="store_true", help="suppress per-event progress output")
    return p


def _apply_cli(opts: BenchmarkOptions, args: argparse.Namespace) -> BenchmarkOptions:
    if args.test:
        opts.tests = tuple(args.test)
    if args.config_set:
        opts.config_sets = tuple(args.config_set)
    for field in (
        "pi_bin",
        "base_url",
        "model",
        "repo",
        "repo_ref",
        "test_cmd",
        "paper",
        "workspace_root",
        "output_dir",
        "metrics_dir",
        "python_version",
    ):
        value = getattr(args, field)
        if value is not None:
            if field in ("paper", "workspace_root", "output_dir", "metrics_dir"):
                value = Path(value).expanduser()
            elif field == "base_url":
                value = str(value).rstrip("/")
            setattr(opts, field, value)
    if args.min_context is not None:
        opts.min_context_tokens = args.min_context
    if args.shallow is not None:
        opts.shallow = args.shallow
    opts.max_turns = args.max_turns
    opts.turn_timeout_s = args.turn_timeout
    opts.stub_pi = args.stub_pi
    opts.skip_venv = args.skip_venv
    opts.skip_metrics = args.skip_metrics
    opts.skip_referee = args.skip_referee
    opts.clean_workspace = args.clean
    opts.quiet = args.quiet

    if opts.max_turns < 1:
        die("--max-turns must be >= 1")
    if opts.turn_timeout_s <= 0:
        die("--turn-timeout must be > 0")
    if opts.min_context_tokens < 0:
        die("--min-context must be >= 0")
    if opts.shallow is not None and opts.shallow < 1:
        die("--shallow must be >= 1")
    return opts


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    opts = _apply_cli(BenchmarkOptions.from_env(), args)

    if args.metrics_selftest:
        return run_metrics_selftest(opts)
    if args.pdf_selftest:
        return run_pdf_selftest(opts)

    config_sets = [config_set_by_name(n) for n in (opts.config_sets or [cs.name for cs in CONFIG_SETS])]

    engine: pi_runner.EngineInfo | None = None
    try:
        engine = pi_runner.detect_engine(opts.base_url)
        print(
            f"engine: {engine.engine} @ {engine.base_url} | model={engine.model_id} "
            f"ctx={engine.context_window} target={engine.target}"
        )
    except SystemExit as exc:
        if not opts.stub_pi:
            raise
        print(f"warning: engine detection failed (stub mode continues): {exc}")

    model_id = opts.model or (engine.model_id if engine else "stub-model")
    context_window = engine.context_window if engine else pi_runner.FALLBACK_CONTEXT_WINDOW

    stamp = _utcnow().strftime("%Y%m%dT%H%M%SZ")
    root = opts.workspace_root.expanduser() / stamp
    root.mkdir(parents=True, exist_ok=True)
    agent_dir = root / "agent-dir"
    pi_runner.setup_agent_dir(
        agent_dir,
        base_url=engine.base_url if engine else opts.base_url,
        model_id=model_id,
        context_window=context_window,
        subagent_ext_src=Path(__file__).resolve().parent / "subagent_ext",
    )
    session_dir = root / "sessions"

    harness_log = root / "harness.log"

    def log(msg: str) -> None:
        line = f"{_utcnow().isoformat(timespec='seconds')} {msg}"
        with harness_log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if not opts.quiet:
            print(line, flush=True)

    summary: dict[str, Any] = {
        "stamp": stamp,
        "engine": (
            {
                "engine": engine.engine,
                "target": engine.target,
                "container": engine.container,
                "model_id": model_id,
                "context_window": context_window,
                "base_url": engine.base_url if engine else opts.base_url,
            }
            if engine
            else None
        ),
        "config_sets": [cs.name for cs in config_sets],
        "tests": [],
        "options": {
            "tests": list(opts.tests),
            "max_turns": opts.max_turns,
            "min_context_tokens": opts.min_context_tokens,
            "stub_pi": opts.stub_pi,
            "skip_metrics": opts.skip_metrics,
            "repo": opts.repo,
            "repo_ref": opts.repo_ref,
            "test_cmd": opts.test_cmd,
            "paper": str(opts.paper),
        },
    }

    metrics_dir = Path(opts.metrics_dir or DEFAULT_METRICS_DIR).expanduser()
    output_dir = (opts.output_dir or Path.cwd()).expanduser().resolve()
    summary_path = root / "run-summary.json"
    keep_dir = metrics_dir / "benchmark"

    def _save_summary() -> None:
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        keep_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(summary_path, keep_dir / f"run-summary-{stamp}.json")

    for cs in config_sets:
        for test in opts.tests:
            log(f"=== {cs.name}/{test}: starting ===")
            entry = run_one_test(
                test=test,
                cs_name=cs.name,
                opts=opts,
                engine=engine,
                agent_dir=agent_dir,
                session_dir=session_dir,
                root=root,
                output_dir=output_dir,
                model_id=model_id,
                log=log,
            )
            summary["tests"].append(entry)
            _save_summary()
            log(f"=== {cs.name}/{test}: {entry['status']} ({entry.get('duration_s', '?')}s) ===")

    _save_summary()

    if opts.clean_workspace:
        shutil.rmtree(root, ignore_errors=True)

    # Human-readable summary.
    print()
    print(f"== benchmark summary ({stamp}) ==")
    for entry in summary["tests"]:
        ctx_met = "yes" if entry.get("context_target_met") else "no"
        metrics = entry.get("metrics")
        metrics_s = f"{metrics['rows']} rows/{metrics['request_rows']} req" if metrics else "skipped"
        pc = entry.get("post_checks", {})
        print(
            f"  [{entry['config_set']}/{entry['test']}] {entry['status']} | "
            f"turns={len(entry.get('turns', []))} | max_ctx={entry.get('max_context_tokens', 0)} "
            f"(target {opts.min_context_tokens}: {ctx_met}) | metrics={metrics_s} | "
            f"tasks={pc.get('tasks_done', 0)}/{pc.get('tasks_total', 0)} done | "
            f"worktrees={pc.get('worktrees', 0)} | commits={pc.get('commits', 0)}"
        )
        for w in entry.get("warnings", []):
            print(f"      warning: {w}")
        if entry.get("export_dir"):
            ref_s = " + referee" if entry.get("referee_assessment") else ""
            print(f"      artifacts: {entry['export_dir']}{ref_s}")
    print(f"  workspace: {root}{' (deleted)' if opts.clean_workspace else ''}")
    print(f"  run summary: {keep_dir / f'run-summary-{stamp}.json'}")

    return 0 if all(e["status"] in ("ok", "ok-with-warnings") for e in summary["tests"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
