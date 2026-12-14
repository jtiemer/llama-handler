"""Artifact export and fresh-context referee assessment for benchmark runs.

Handles dropping human-inspectable benchmark outputs under ``benchmark/`` in
the caller's working directory (or `--output-dir`):

- Text test: ``benchmark/<TIMESTAMP>-text/`` containing compiled PDF(s),
  created markdown files (`main.md`, `chapters/*.md`, `TASKS.md`,
  `BENCHMARK_SUMMARY.md`, etc.), and `REFEREE_ASSESSMENT.md`.
- Code test: ``benchmark/<TIMESTAMP>-coding/`` containing documented handoffs
  as ``<TIMESTAMP>-handoff-<X>-to-<Y>.md`` (raw handoff docs, worker reports,
  and reviewer good/bad assessments extracted from the RPC transcript and
  workspace `handoff/` files), `TASKS.md`, `BENCHMARK_SUMMARY.md`, and
  `REFEREE_ASSESSMENT.md`.

For both tests, runs a fresh-context, read-only referee agent session (isolated
from the main session history) that compares the produced result directly
against the starting task specification and baseline repo/paper.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import pi_runner, prompts
from .config import BenchmarkOptions, ConfigSet, repo_name_from_url

_SCAFFOLD_FILES = {"AGENTS.md", "handoff/HANDOFF_TEMPLATE.md"}
_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_TASK_ID_RE = re.compile(r"\b(T\d+(?:\.\d+)*)\b")


def _slug(value: str, default: str = "agent") -> str:
    cleaned = _SAFE_SLUG_RE.sub("-", value.strip().lower()).strip("-")
    return cleaned or default


def _format_ts(raw: Any, fallback: str) -> str:
    """Format an epoch-ms / ISO timestamp to compact UTC `YYYYMMDDTHHMMSSZ`."""
    if isinstance(raw, (int, float)) and raw > 0:
        secs = raw / 1000.0 if raw > 1e11 else float(raw)
        return datetime.fromtimestamp(secs, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        except ValueError:
            pass
    return fallback


def _unique_path(base_dir: Path, filename: str) -> Path:
    """Return a non-colliding path inside `base_dir`, appending `-2`, `-3`, ... if needed."""
    candidate = base_dir / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    idx = 2
    while True:
        alt = base_dir / f"{stem}-{idx}{suffix}"
        if not alt.exists():
            return alt
        idx += 1


def make_export_dir(output_dir: Path, *, test: str, timestamp: str) -> Path:
    """Create `<output_dir>/benchmark/<TIMESTAMP>-{text|coding}` (deduplicating on collision)."""
    suffix = "text" if test == "text" else "coding"
    parent = output_dir / "benchmark"
    parent.mkdir(parents=True, exist_ok=True)
    candidate = parent / f"{timestamp}-{suffix}"
    if candidate.exists():
        idx = 2
        while (parent / f"{timestamp}-{idx}-{suffix}").exists():
            idx += 1
        candidate = parent / f"{timestamp}-{idx}-{suffix}"
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


# ---------------------------------------------------------------------------
# Text benchmark artifact export
# ---------------------------------------------------------------------------


def export_text_artifacts(workdir: Path, export_dir: Path) -> list[str]:
    """Copy compiled PDF(s), QMD/MD files, BibTeX files, and Graphviz figures into export_dir."""
    exported: list[str] = []
    if not workdir.is_dir():
        return exported

    allowed_exts = {".pdf", ".md", ".qmd", ".bib", ".dot", ".png", ".svg"}
    for path in sorted(workdir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(workdir)
        # Skip .git internals, hidden directories, and harness pipeline scaffolding.
        if any(part.startswith(".") for part in rel.parts):
            continue
        if rel.parts and rel.parts[0] == "pipeline":
            continue
        rel_posix = rel.as_posix()
        if rel_posix in _SCAFFOLD_FILES:
            continue
        ext = path.suffix.lower()
        # Never export the input source `paper.pdf`.
        if ext == ".pdf" and rel_posix == "paper.pdf":
            continue
        if ext not in allowed_exts:
            continue
        dst = export_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        exported.append(rel_posix)
    return exported


# ---------------------------------------------------------------------------
# Code benchmark handoff extraction & export
# ---------------------------------------------------------------------------


def _extract_assistant_text_from_messages(messages: Any) -> str:
    """Extract all assistant text blocks from a subagent `SingleResult.messages` list."""
    if not isinstance(messages, list):
        return ""
    chunks: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            chunks.append(content.strip())
        elif isinstance(content, list):
            parts = [
                str(part.get("text", "")).strip()
                for part in content
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
            ]
            if parts:
                chunks.append("\n\n".join(parts))
    return "\n\n---\n\n".join(chunks)


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(part.get("text", "")).strip()
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
        ]
        return "\n\n".join(parts)
    return ""


def _iter_subagent_tool_events(transcript: Path) -> list[tuple[str, dict[str, Any], str]]:
    """Extract `(timestamp_str, details_dict, fallback_text)` for each completed `subagent` tool call."""
    if not transcript.is_file():
        return []
    events: list[tuple[str, dict[str, Any], str]] = []
    seen_call_ids: set[str] = set()
    fallback_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    with transcript.open(encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue

            etype = obj.get("type")
            details: Any = None
            tool_name: Any = None
            call_id: str | None = None
            ts_raw: Any = obj.get("timestamp")
            fallback_text = ""

            if etype == "tool_execution_end":
                tool_name = obj.get("toolName") or obj.get("name")
                call_id = obj.get("toolCallId")
                res = obj.get("result")
                if isinstance(res, dict):
                    details = res.get("details")
                    fallback_text = _extract_content_text(res.get("content"))
            elif etype == "message_end":
                msg = obj.get("message")
                if isinstance(msg, dict) and msg.get("role") == "toolResult":
                    tool_name = msg.get("toolName")
                    call_id = msg.get("toolCallId")
                    details = msg.get("details")
                    ts_raw = msg.get("timestamp") or ts_raw
                    fallback_text = _extract_content_text(msg.get("content"))

            if tool_name != "subagent" or not isinstance(details, dict):
                continue
            results = details.get("results")
            if not isinstance(results, list) or not results:
                continue
            if isinstance(call_id, str) and call_id:
                if call_id in seen_call_ids:
                    continue
                seen_call_ids.add(call_id)
            events.append((_format_ts(ts_raw, fallback_ts), details, fallback_text))
    return events


def _format_usage_line(usage: Any) -> str:
    if not isinstance(usage, dict):
        return ""
    bits = []
    for label, key in (
        ("turns", "turns"),
        ("in", "input"),
        ("out", "output"),
        ("cache_read", "cacheRead"),
        ("ctx", "contextTokens"),
    ):
        val = usage.get(key)
        if isinstance(val, int) and val > 0:
            bits.append(f"{label}={val}")
    return ", ".join(bits)


def export_code_artifacts(
    workdir: Path,
    transcript: Path,
    export_dir: Path,
    *,
    default_timestamp: str,
) -> list[str]:
    """Document code-task handoffs as `<TIMESTAMP>-handoff-<X>-to-<Y>.md` plus summary docs."""
    exported: list[str] = []

    # 1. Extract every subagent dispatch and return assessment from the RPC transcript.
    for ev_ts, details, fallback_text in _iter_subagent_tool_events(transcript):
        mode = str(details.get("mode") or "single")
        results = details.get("results") or []
        prev_agent = "orchestrator"

        for idx, item in enumerate(results):
            if not isinstance(item, dict):
                continue
            target_agent = _slug(str(item.get("agent") or "subagent"), "subagent")
            sender = "orchestrator" if mode != "chain" or idx == 0 else prev_agent
            task_text = str(item.get("task") or "").strip()
            task_id_match = _TASK_ID_RE.search(task_text)
            task_id = task_id_match.group(1) if task_id_match else None
            status = str(item.get("status") or "unknown")
            model = item.get("model") or ""
            usage_line = _format_usage_line(item.get("usage"))

            # Outbound handoff: sender -> target_agent
            out_path = _unique_path(export_dir, f"{ev_ts}-handoff-{sender}-to-{target_agent}.md")
            out_lines = [
                f"# Handoff: {sender} -> {target_agent}",
                "",
                f"- **Timestamp (UTC):** {ev_ts}",
                f"- **Mode:** {mode}",
                f"- **Direction:** `{sender}` → `{target_agent}`",
            ]
            if task_id:
                out_lines.append(f"- **Task ID:** `{task_id}`")
            if model:
                out_lines.append(f"- **Model:** `{model}`")
            out_lines.extend(["", "## Raw Handoff Document", "", task_text or "(empty task text)", ""])
            out_path.write_text("\n".join(out_lines), encoding="utf-8")
            exported.append(out_path.name)

            # Return handoff / raw assessment: target_agent -> orchestrator (or next chain step)
            receiver = "orchestrator"
            if mode == "chain" and idx + 1 < len(results) and isinstance(results[idx + 1], dict):
                receiver = _slug(str(results[idx + 1].get("agent") or "orchestrator"), "orchestrator")
            response_text = _extract_assistant_text_from_messages(item.get("messages"))
            if not response_text and len(results) == 1:
                response_text = fallback_text
            err_msg = str(item.get("errorMessage") or "").strip()
            stderr_text = str(item.get("stderr") or "").strip()

            ret_path = _unique_path(export_dir, f"{ev_ts}-handoff-{target_agent}-to-{receiver}.md")
            ret_lines = [
                f"# Handoff & Assessment: {target_agent} -> {receiver}",
                "",
                f"- **Timestamp (UTC):** {ev_ts}",
                f"- **Mode:** {mode}",
                f"- **Direction:** `{target_agent}` → `{receiver}`",
                f"- **Status:** `{status}`",
            ]
            if task_id:
                ret_lines.append(f"- **Task ID:** `{task_id}`")
            if model:
                ret_lines.append(f"- **Model:** `{model}`")
            if usage_line:
                ret_lines.append(f"- **Usage:** {usage_line}")
            if item.get("stopReason"):
                ret_lines.append(f"- **Stop reason:** `{item['stopReason']}`")
            ret_lines.extend(
                [
                    "",
                    "## Raw Report & Assessments (Good / Bad / Comments)",
                    "",
                    response_text or "(no assistant text captured)",
                    "",
                ]
            )
            if err_msg:
                ret_lines.extend(["## Error Message", "", err_msg, ""])
            if stderr_text:
                ret_lines.extend(["## Stderr", "", "```text", stderr_text, "```", ""])
            ret_path.write_text("\n".join(ret_lines), encoding="utf-8")
            exported.append(ret_path.name)

            prev_agent = target_agent

    # 2. Also capture any handoff markdown files written inside `repo/handoff/`.
    handoff_dir = workdir / "handoff"
    if handoff_dir.is_dir():
        for src in sorted(handoff_dir.glob("*.md")):
            if src.name == "HANDOFF_TEMPLATE.md":
                continue
            stem_slug = _slug(src.stem, "doc")
            mtime_ts = _format_ts(src.stat().st_mtime, default_timestamp)
            dst = _unique_path(export_dir, f"{mtime_ts}-handoff-workspace-to-{stem_slug}.md")
            content = src.read_text(encoding="utf-8", errors="replace")
            header = f"<!-- Exported from workspace: handoff/{src.name} -->\n\n"
            dst.write_text(header + content, encoding="utf-8")
            exported.append(dst.name)

    # 3. Copy top-level benchmark tracking/summary docs for context when reviewing handoffs.
    for name in ("TASKS.md", "BENCHMARK_SUMMARY.md"):
        src = workdir / name
        if src.is_file():
            shutil.copy2(src, export_dir / name)
            exported.append(name)

    return exported


# ---------------------------------------------------------------------------
# Fresh-context referee assessment
# ---------------------------------------------------------------------------


def _extract_last_assistant_from_transcript(transcript: Path) -> str:
    """Fallback extractor if `get_last_assistant_text` is unavailable."""
    if not transcript.is_file():
        return ""
    last = ""
    with transcript.open(encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict) or obj.get("type") != "message_end":
                continue
            msg = obj.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                txt = _extract_content_text(msg.get("content"))
                if txt:
                    last = txt
    return last


def run_referee_assessment(
    *,
    test: str,
    cs: ConfigSet,
    opts: BenchmarkOptions,
    agent_dir: Path,
    ws: Path,
    workdir: Path,
    export_dir: Path,
    model_id: str,
    effective_test_cmd: str,
    stub_path: Path | None,
    log,
) -> Path | None:
    """Run a fresh-context, read-only referee agent and write `REFEREE_ASSESSMENT.md`."""
    referee_sessions = ws / "referee-sessions"
    referee_sessions.mkdir(parents=True, exist_ok=True)
    referee_transcript = ws / "referee-transcript.jsonl"
    referee_stderr = ws / "referee-stderr.log"

    cmd = pi_runner.build_pi_cmd(
        opts,
        agent_dir=agent_dir,
        session_dir=referee_sessions,
        run_name=f"bench-referee-{test}-{cs.name}",
        model_id=model_id,
        stub_pi_path=stub_path,
        tools=pi_runner.READ_ONLY_TOOLS,
        offline=(test == "code" or opts.offline),
    )
    env = pi_runner.pi_env(agent_dir, cs)
    env["BENCH_TEST"] = test
    env["BENCH_ROLE"] = "referee"

    if test == "code":
        prompt = prompts.referee_prompt_code(
            repo_name=repo_name_from_url(opts.repo),
            repo_ref=opts.repo_ref,
            test_cmd=effective_test_cmd,
            parallelism=cs.parallelism,
            export_dir=str(export_dir),
        )
    else:
        prompt = prompts.referee_prompt_text(
            paper_name=Path(opts.paper).name,
            parallelism=cs.parallelism,
            export_dir=str(export_dir),
        )

    client = pi_runner.PiRpcClient(
        cmd,
        cwd=workdir,
        env=env,
        transcript=referee_transcript,
        stderr_log=referee_stderr,
        turn_timeout_s=opts.turn_timeout_s,
        verbose=not opts.quiet,
    )
    log(f"[{test}/{cs.name}] starting fresh-context referee assessment")
    client.start()
    try:
        result = client.send_prompt(prompt, timeout=opts.turn_timeout_s)
        if not result.settled:
            client.abort()
            raise pi_runner.PiRpcError(
                "referee turn did not settle: " + ("; ".join(result.errors) or "timeout")
            )
        text = client.get_last_assistant_text() or ""
    finally:
        client.close()

    if not text.strip():
        text = _extract_last_assistant_from_transcript(referee_transcript)
    if not text.strip():
        raise pi_runner.PiRpcError("referee returned empty assessment")

    out_path = export_dir / "REFEREE_ASSESSMENT.md"
    out_path.write_text(text.rstrip() + "\n", encoding="utf-8")
    log(f"[{test}/{cs.name}] referee assessment written: {out_path}")
    return out_path
