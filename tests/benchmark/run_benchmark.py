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
_STAMP_DIR_RE = re.compile(r"^\d{8}T\d{6}Z$")
_VERDICT_RE = re.compile(r"\bVERDICT:\s*(APPROVED|REWORK)\b", re.IGNORECASE)
_STATUS_REPORT_RE = re.compile(r"\bSTATUS:\s*(DONE|BLOCKED)\b", re.IGNORECASE)
_IMPORTANT_FILES = frozenset(
    {"TASKS.md", "BENCHMARK_SUMMARY.md", "main.md", "main.qmd", "references.bib", "review.pdf", "AGENTS.md"}
)
_IMPORTANT_DIRS = ("handoff/", "chapters/", "figures/", "bib/", "pipeline/")
_WATCHED_MTIME_FILES = (
    "TASKS.md",
    "BENCHMARK_SUMMARY.md",
    "main.md",
    "main.qmd",
    "references.bib",
    "review.pdf",
)
_BIB_ENTRY_RE = re.compile(r"(?m)^@\w+\s*\{")


def _strip_fenced_blocks(text: str) -> str:
    """Remove fenced markdown code blocks so example checkboxes are never parsed."""
    return _UNCLOSED_FENCE_RE.sub("", _FENCED_BLOCK_RE.sub("", text))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def resolve_resume_dir(resume_arg: str, workspace_root: Path) -> Path:
    """Resolve `--resume <path|latest>` to an existing benchmark run directory."""
    raw = resume_arg.strip()
    if raw.lower() == "latest":
        base = workspace_root.expanduser()
        if not base.is_dir():
            die(f"resume failed: workspace root does not exist: {base}")
        candidates = sorted(
            (p for p in base.iterdir() if p.is_dir() and _STAMP_DIR_RE.match(p.name)),
            key=lambda p: p.name,
            reverse=True,
        )
        if not candidates:
            die(f"resume failed: no benchmark run directories found under {base}")
        return candidates[0].resolve()

    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        die(f"resume directory not found: {path}")
    markers = (
        path / "harness.log",
        path / "run-summary.json",
        path / "agent-dir",
        path / "sessions",
    )
    if not any(m.exists() for m in markers):
        die(f"not a benchmark run directory (missing harness.log/run-summary.json/agent-dir): {path}")
    return path


def _parse_tasks_snapshot(tasks_md: Path) -> dict[str, Any] | None:
    """Parse TASKS.md into ordered task ID lists for progress diff logging."""
    if not tasks_md.is_file():
        return None
    try:
        text = _strip_fenced_blocks(tasks_md.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    done: list[str] = []
    open_ids: list[str] = []
    blocked: list[str] = []
    for m in TASKS_RE.finditer(text):
        mark, tid = m.group(1), m.group(2)
        if mark.lower() == "x":
            done.append(tid)
        else:
            open_ids.append(tid)
            line_start = text.rfind("\n", 0, m.start()) + 1
            line_end = text.find("\n", m.end())
            line = text[line_start : line_end if line_end != -1 else len(text)]
            if "(BLOCKED)" in line.upper():
                blocked.append(tid)
    return {
        "done": done,
        "open": open_ids,
        "blocked": blocked,
        "total": len(done) + len(open_ids),
        "status_done": bool(STATUS_DONE_RE.search(text)),
    }


def _summarize_task_title(task: str, max_len: int = 80) -> str:
    """Extract a concise single-line task title from a subagent task/handoff prompt."""
    first = ""
    for raw_line in task.splitlines():
        line = raw_line.strip()
        if line:
            first = line
            break
    if not first:
        return "(untitled task)"
    first = re.sub(r"^#+\s*", "", first)
    first = re.sub(r"^[-*]\s*", "", first)
    first = re.sub(r"^Subagent\s+handoff\s*[—–-]\s*", "", first, flags=re.IGNORECASE)
    first = first.replace("`", "").replace("**", "")
    first = " ".join(first.split())
    if len(first) > max_len:
        return first[: max_len - 3].rstrip() + "..."
    return first or "(untitled task)"


def _extract_subagent_verdict(item: dict[str, Any]) -> str | None:
    """Extract a concise VERDICT/STATUS marker from a finished subagent result."""
    messages = item.get("messages")
    if not isinstance(messages, list):
        return None
    text_chunks: list[str] = []
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            text_chunks.append(content)
            break
        if isinstance(content, list):
            parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
            ]
            if parts:
                text_chunks.append("\n".join(parts))
                break
    if not text_chunks:
        return None
    text = text_chunks[0]
    m_v = _VERDICT_RE.search(text)
    if m_v:
        return f"VERDICT: {m_v.group(1).upper()}"
    m_s = _STATUS_REPORT_RE.search(text)
    if m_s:
        return f"STATUS: {m_s.group(1).upper()}"
    return None


def _format_tok_short(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1000:
        return f"{round(count / 1000)}k"
    return str(count)


def _format_subagent_finish_meta(item: dict[str, Any], duration_s: float | None) -> str:
    parts: list[str] = []
    verdict = _extract_subagent_verdict(item)
    if verdict:
        parts.append(verdict)
    usage = item.get("usage")
    if isinstance(usage, dict):
        turns = usage.get("turns")
        if isinstance(turns, int) and turns > 0:
            parts.append(f"{turns} turn{'s' if turns != 1 else ''}")
        ctx = usage.get("contextTokens")
        if isinstance(ctx, int) and ctx > 0:
            parts.append(f"ctx={_format_tok_short(ctx)}")
    if duration_s is not None and duration_s >= 0.5:
        parts.append(f"{round(duration_s)}s")
    err = str(item.get("errorMessage") or "").strip()
    if err and item.get("status") in ("failed", "aborted"):
        short_err = " ".join(err.split())[:80]
        parts.append(f"err={short_err}")
    return f" ({', '.join(parts)})" if parts else ""


class BenchmarkProgressTracker:
    """Observer for pi RPC events that emits terse progress milestones to `harness.log` / stdout.

    Tracks subagent role/task start & stop transitions, high-signal workspace file
    updates (`TASKS.md` diffs, `handoff/`, `chapters/`, `main.md`, `review.pdf`,
    `BENCHMARK_SUMMARY.md`), and `git commit`/`git merge` milestones without
    adding prompt overhead or per-token log spam.
    """

    def __init__(self, *, workdir: Path, prefix: str, log) -> None:
        self._workdir = workdir.resolve()
        self._prefix = prefix
        self._log = log
        self._active_calls: dict[str, dict[str, Any]] = {}
        self._tasks_snap: dict[str, Any] | None = _parse_tasks_snapshot(self._workdir / "TASKS.md")
        self._watched_mtimes: dict[str, int] = {}
        for rel in _WATCHED_MTIME_FILES:
            st = self._stat_mtime(self._workdir / rel)
            if st is not None:
                self._watched_mtimes[rel] = st
        self._last_head: str | None = self._read_head()

    def _emit(self, msg: str) -> None:
        self._log(f"{self._prefix} {msg}")

    @staticmethod
    def _stat_mtime(path: Path) -> int | None:
        try:
            return path.stat().st_mtime_ns if path.is_file() else None
        except OSError:
            return None

    def _read_head(self) -> str | None:
        if not (self._workdir / ".git").exists():
            return None
        proc = _git(["rev-parse", "--short", "HEAD"], self._workdir)
        return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None

    def _rel_important_path(self, raw_path: Any) -> str | None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        p = Path(raw_path)
        p = p.resolve() if p.is_absolute() else (self._workdir / p).resolve()
        try:
            rel = p.relative_to(self._workdir).as_posix()
        except ValueError:
            return None
        if rel in _IMPORTANT_FILES or any(rel.startswith(d) for d in _IMPORTANT_DIRS):
            return rel
        return None

    def _format_tasks_update(self, verb: str) -> str:
        cur = _parse_tasks_snapshot(self._workdir / "TASKS.md")
        prev = self._tasks_snap
        self._tasks_snap = cur
        if cur is None:
            return f"file {verb}: TASKS.md"
        bits = [f"{len(cur['done'])}/{cur['total']} done"]
        if cur["blocked"]:
            bits.append(f"{len(cur['blocked'])} blocked")
        elif cur["open"]:
            bits.append(f"{len(cur['open'])} open")
        if cur["status_done"]:
            bits.append("Status: done")
        if prev is not None:
            prev_done = set(prev["done"])
            prev_blocked = set(prev["blocked"])
            added_done = [t for t in cur["done"] if t not in prev_done]
            added_blocked = [t for t in cur["blocked"] if t not in prev_blocked]
            if added_done:
                shown = ", ".join(added_done[:6]) + ("..." if len(added_done) > 6 else "")
                bits.append(f"+done: {shown}")
            if added_blocked:
                shown = ", ".join(added_blocked[:4]) + ("..." if len(added_blocked) > 4 else "")
                bits.append(f"+blocked: {shown}")
        return f"file {verb}: TASKS.md ({', '.join(bits)})"

    def _check_watched_files(self, *, skip: str | None = None) -> None:
        for rel in _WATCHED_MTIME_FILES:
            if rel == skip:
                continue
            path = self._workdir / rel
            mtime = self._stat_mtime(path)
            if mtime is None or self._watched_mtimes.get(rel) == mtime:
                continue
            self._watched_mtimes[rel] = mtime
            if rel == "TASKS.md":
                self._emit(self._format_tasks_update("updated"))
            elif rel == "review.pdf":
                try:
                    kb = max(1, path.stat().st_size // 1024)
                    self._emit(f"file updated: review.pdf ({kb} KB)")
                except OSError:
                    self._emit("file updated: review.pdf")
            else:
                self._emit(f"file updated: {rel}")

    def _check_git_commit(self, command: str) -> None:
        if "git commit" not in command and "git merge" not in command:
            return
        head = self._read_head()
        if head and head != self._last_head:
            self._last_head = head
            proc = _git(["log", "-1", "--format=%s"], self._workdir)
            subj = proc.stdout.strip()[:90] if proc.returncode == 0 else ""
            self._emit(f"commit {head}: {subj}" if subj else f"commit {head}")

    def _on_subagent_start(self, call_id: str, args: dict[str, Any], now: float) -> None:
        if isinstance(args.get("tasks"), list) and args["tasks"]:
            mode = "parallel"
            raw_items = [x for x in args["tasks"] if isinstance(x, dict)]
        elif isinstance(args.get("chain"), list) and args["chain"]:
            mode = "chain"
            raw_items = [x for x in args["chain"] if isinstance(x, dict)]
        else:
            mode = "single"
            raw_items = [{"agent": args.get("agent"), "task": args.get("task")}]

        items = [
            {
                "agent": str(it.get("agent") or "subagent"),
                "title": _summarize_task_title(str(it.get("task") or "")),
            }
            for it in raw_items
        ]
        state: dict[str, Any] = {
            "tool": "subagent",
            "mode": mode,
            "started_at": now,
            "items": items,
            "statuses": {},
            "item_starts": {},
        }
        self._active_calls[call_id] = state
        total = len(items)
        if total > 1:
            self._emit(f"subagent batch start ({mode}, {total} tasks)")
        elif total == 1:
            state["statuses"][0] = "running"
            state["item_starts"][0] = now
            self._emit(f"subagent start: {items[0]['agent']} — {items[0]['title']}")

    def _process_subagent_results(
        self, state: dict[str, Any], results: list[Any], now: float, *, final: bool
    ) -> None:
        items = state["items"]
        total = max(len(results), len(items))
        statuses: dict[int, str] = state["statuses"]
        item_starts: dict[int, float] = state["item_starts"]

        for idx, item in enumerate(results):
            if not isinstance(item, dict):
                continue
            status = str(item.get("status") or ("completed" if final else "pending"))
            agent = str(item.get("agent") or (items[idx]["agent"] if idx < len(items) else "subagent"))
            title = (
                items[idx]["title"]
                if idx < len(items)
                else _summarize_task_title(str(item.get("task") or ""))
            )
            slot = f" [{idx + 1}/{total}]" if total > 1 else ""
            prev = statuses.get(idx)

            if status == "running" and prev not in ("running", "completed", "failed", "aborted"):
                statuses[idx] = "running"
                item_starts[idx] = now
                self._emit(f"subagent start{slot}: {agent} — {title}")
            elif status in ("completed", "failed", "aborted") and prev != status:
                statuses[idx] = status
                started = item_starts.get(idx, state["started_at"])
                meta = _format_subagent_finish_meta(item, now - started)
                self._emit(f"subagent stop{slot}: {agent} — {title} -> {status}{meta}")

    def handle_event(self, obj: dict[str, Any]) -> None:
        etype = obj.get("type")
        if etype not in ("tool_execution_start", "tool_execution_update", "tool_execution_end"):
            return
        tool_name = str(obj.get("toolName") or obj.get("name") or "")
        call_id = str(obj.get("toolCallId") or "")
        now = time.monotonic()

        if etype == "tool_execution_start":
            raw_args = obj.get("args")
            args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
            if tool_name == "subagent":
                self._on_subagent_start(call_id, args, now)
            elif tool_name in ("write", "edit", "bash"):
                self._active_calls[call_id] = {"tool": tool_name, "args": args, "started_at": now}
            return

        if etype == "tool_execution_update":
            if tool_name != "subagent":
                return
            state = self._active_calls.get(call_id)
            if state is None:
                raw_args = obj.get("args")
                args = raw_args if isinstance(raw_args, dict) else {}
                self._on_subagent_start(call_id, args, now)
                state = self._active_calls[call_id]
            partial = obj.get("partialResult")
            details = partial.get("details") if isinstance(partial, dict) else None
            results = details.get("results") if isinstance(details, dict) else None
            if isinstance(results, list):
                self._process_subagent_results(state, results, now, final=False)
            return

        # tool_execution_end
        is_error = bool(obj.get("isError"))
        state = self._active_calls.pop(call_id, None)

        if tool_name == "subagent":
            res = obj.get("result")
            details = res.get("details") if isinstance(res, dict) else None
            results = details.get("results") if isinstance(details, dict) else None
            if state is None:
                mode = str(details.get("mode") or "single") if isinstance(details, dict) else "single"
                state = {
                    "tool": "subagent",
                    "mode": mode,
                    "started_at": now,
                    "items": [],
                    "statuses": {},
                    "item_starts": {},
                }
            if isinstance(results, list):
                self._process_subagent_results(state, results, now, final=True)
                if len(results) > 1:
                    ok_n = sum(1 for r in results if isinstance(r, dict) and r.get("status") == "completed")
                    started_at = state["started_at"]
                    dur = round(now - started_at) if isinstance(started_at, (int, float)) else 0
                    dur_s = f" ({dur}s)" if dur > 0 else ""
                    self._emit(
                        f"subagent batch done ({state['mode']}): {ok_n}/{len(results)} completed{dur_s}"
                    )
            self._check_watched_files()
            return

        if is_error:
            return

        raw_state_args = (state or {}).get("args")
        raw_ev_args = obj.get("args")
        if isinstance(raw_state_args, dict):
            end_args: dict[str, Any] = raw_state_args
        elif isinstance(raw_ev_args, dict):
            end_args = raw_ev_args
        else:
            end_args = {}
        if tool_name in ("write", "edit"):
            rel = self._rel_important_path(end_args.get("path") or end_args.get("file_path"))
            if rel is not None:
                verb = "written" if tool_name == "write" else "edited"
                st = self._stat_mtime(self._workdir / rel)
                if st is not None and rel in _WATCHED_MTIME_FILES:
                    self._watched_mtimes[rel] = st
                if rel == "TASKS.md":
                    self._emit(self._format_tasks_update(verb))
                else:
                    self._emit(f"file {verb}: {rel}")
        elif tool_name == "bash":
            cmd = str(end_args.get("command") or "")
            self._check_watched_files()
            self._check_git_commit(cmd)


def _find_harness_log_start_utc(harness_log: Path, cs_name: str, test: str) -> datetime | None:
    """Recover the first start timestamp for `(cs_name, test)` from `harness.log`."""
    if not harness_log.is_file():
        return None
    marker = f"=== {cs_name}/{test}: starting ==="
    try:
        with harness_log.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if marker in line:
                    token = line.split(" ", 1)[0].strip()
                    ts = pi_runner._parse_iso_utc(token)
                    if ts is not None:
                        return ts
    except OSError:
        return None
    return None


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
        "bib_entries": 0,
        "figures": 0,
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
            state["chapters"] = sum(
                1 for p in chapters_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".qmd"}
            )
        ref_bib = repo / "references.bib"
        if ref_bib.is_file():
            try:
                bib_txt = ref_bib.read_text(encoding="utf-8", errors="replace")
                state["bib_entries"] = len(_BIB_ENTRY_RE.findall(bib_txt))
            except OSError:
                pass
        fig_dir = repo / "figures"
        if fig_dir.is_dir():
            state["figures"] = sum(1 for _ in fig_dir.glob("*.dot"))
        pdf = repo / "review.pdf"
        state["pdf_ok"] = _is_valid_pdf(pdf)
    summary = repo / "BENCHMARK_SUMMARY.md"
    state["summary_ok"] = summary.is_file() and summary.stat().st_size > 0
    return state


def _effective_workspace_root(opts: BenchmarkOptions) -> Path:
    """Resolve run workspace root (`--workspace-root` or `<output_dir or cwd>/benchmark`)."""
    if opts.workspace_root is not None:
        return opts.workspace_root.expanduser().resolve()
    base = (opts.output_dir or Path.cwd()).expanduser().resolve()
    return base / "benchmark"


def _is_mission_complete(test: str, state: dict[str, Any]) -> bool:
    """True only when all unblocked tasks are done, summary exists, and (for text) PDF is valid."""
    if not state.get("summary_ok"):
        return False
    if int(state.get("tasks_total") or 0) <= 0:
        return False
    if int(state.get("tasks_open_unblocked") or 0) > 0:
        return False
    return test != "text" or bool(state.get("pdf_ok"))


def _missing_deliverables(test: str, state: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    if int(state.get("tasks_total") or 0) <= 0:
        missing.append("no parsed tasks in TASKS.md")
    else:
        open_n = int(state.get("tasks_open_unblocked") or 0)
        if open_n > 0:
            missing.append(f"{open_n} open unblocked task(s)")
    if test == "text" and not state.get("pdf_ok"):
        missing.append("missing valid review.pdf")
    if not state.get("summary_ok"):
        missing.append("missing BENCHMARK_SUMMARY.md")
    return missing


def _should_prompt_cleanup(opts: BenchmarkOptions) -> bool:
    if opts.clean_workspace or opts.keep_workspace or opts.stub_pi or opts.quiet:
        return False
    if os.environ.get("LLAMA_HANDLER_NON_INTERACTIVE", "").strip().lower() in ("1", "true", "yes"):
        return False
    return sys.stdin.isatty() and sys.stdout.isatty()


def _prompt_cleanup_workspace(root: Path) -> bool:
    """Prompt the user on successful completion to remove working files while keeping exported artifacts."""
    try:
        ans = input(
            f"\nI am done — delete working files ({root}), leaving only exported benchmark "
            "artifacts & metrics? [y/N]: "
        )
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return ans.strip().lower() in ("y", "yes")


def _choose_next(
    test: str, state: dict[str, Any], sent: set[str], test_cmd: str
) -> tuple[str | None, str | None]:
    """Pick the next turn prompt from observed state; `(None, None)` = mission complete."""
    if _is_mission_complete(test, state):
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
        today = _utcnow().strftime("%Y-%m-%d")
        (repo / "AGENTS.md").write_text(
            prompts.agents_md_review(cs, paper_name, worktree_root=worktree_root, date_str=today),
            encoding="utf-8",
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

    _exclude_git_path(repo, "pipeline/.build/")
    today = _utcnow().strftime("%Y-%m-%d")
    review_pipeline.write_starter_files(repo, paper_name=Path(opts.paper).name, date_str=today)
    _write_fixtures("text", repo, cs, opts, worktree_root=str(ws / "wt"))
    _git_checked(["add", "-A"], repo, "stage scaffolding")
    _git_checked(
        [
            "commit",
            "-m",
            "benchmark scaffolding: paper, AGENTS.md, TASKS.md, handoff template, arXiv pipeline",
        ],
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
    context_window: int = pi_runner.FALLBACK_CONTEXT_WINDOW,
    resume: bool = False,
    prior_entry: dict[str, Any] | None = None,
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

    expected_workdir = ws / ("repo" if test == "code" else "workspace")
    resuming_existing = resume and (expected_workdir / ".git").exists()

    if resuming_existing:
        workdir = expected_workdir
        log(f"[{test}/{cs_name}] resuming existing workspace: {workdir}")
        entry["resumed"] = True
    else:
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
    run_name = f"bench-{test}-{cs_name}"
    effective_test_cmd = _effective_test_cmd(workdir, opts) if test == "code" else opts.test_cmd

    session_file: Path | None = None
    session_start_utc: datetime | None = None
    if resuming_existing and not opts.resume_fresh_session:
        session_file = pi_runner.find_session_for_run(session_dir, run_name=run_name, workdir=workdir)
        if session_file is not None:
            try:
                repair_info = pi_runner.repair_session_file(session_file)
                session_start_utc = repair_info.get("start_utc")
                repaired = repair_info.get("repaired_tool_calls") or []
                truncated = repair_info.get("truncated_lines") or 0
                detail = ""
                if repaired or truncated:
                    detail = (
                        f" (repaired {len(repaired)} dangling tool call(s), {truncated} truncated line(s))"
                    )
                log(f"[{test}/{cs_name}] resuming pi session {session_file.name}{detail}")
            except (OSError, ValueError) as exc:
                msg = f"could not repair prior session {session_file.name} ({exc}); starting fresh session"
                entry["warnings"].append(msg)
                log(f"[{test}/{cs_name}] warning: {msg}")
                session_file = None
        else:
            log(f"[{test}/{cs_name}] no prior pi session found; resuming workspace with fresh session")
    elif resuming_existing and opts.resume_fresh_session:
        log(f"[{test}/{cs_name}] --resume-fresh-session set; starting fresh pi session on existing workspace")

    now_utc = _utcnow()
    if resuming_existing:
        prior_start = pi_runner._parse_iso_utc((prior_entry or {}).get("start_utc"))
        log_start = _find_harness_log_start_utc(root / "harness.log", cs_name, test)
        start_utc = prior_start or session_start_utc or log_start or now_utc
        entry["resumed_at_utc"] = now_utc.isoformat()
        entry["resumed_session"] = str(session_file) if session_file else None
    else:
        start_utc = now_utc

    max_context = int((prior_entry or {}).get("max_context_tokens") or 0)
    pre_state = probe_workspace(test, workdir) if resuming_existing else None

    if resuming_existing and pre_state is not None and _is_mission_complete(test, pre_state):
        log(
            f"[{test}/{cs_name}] resumed workspace already complete "
            "(all unblocked tasks done + deliverables present); skipping agent turns"
        )
        entry["status"] = "ok"
    else:
        cmd = pi_runner.build_pi_cmd(
            opts,
            agent_dir=agent_dir,
            session_dir=session_dir,
            run_name=run_name,
            model_id=model_id,
            stub_pi_path=stub_path,
            session_file=session_file,
            offline=(test == "code" or opts.offline),
        )
        env = pi_runner.pi_env(agent_dir, cs)
        env["BENCH_TEST"] = test
        if resuming_existing:
            env["BENCH_RESUMED"] = "1"
        if os.environ.get("BENCH_STUB_DEFER_SUMMARY"):
            env["BENCH_STUB_DEFER_SUMMARY"] = os.environ["BENCH_STUB_DEFER_SUMMARY"]
        tracker = BenchmarkProgressTracker(workdir=workdir, prefix=f"[{test}/{cs_name}]", log=log)
        client = PiRpcClient(
            cmd,
            cwd=workdir,
            env=env,
            transcript=ws / "transcript.jsonl",
            stderr_log=ws / "stderr.log",
            turn_timeout_s=opts.turn_timeout_s,
            verbose=not opts.quiet,
            on_event=tracker.handle_event,
        )

        sent: set[str] = set()
        if opts.stub_pi:
            prompt = prompts.stub_initial_prompt(test)
        elif resuming_existing and pre_state is not None:
            if test == "code":
                prompt = prompts.resume_prompt_code(
                    pre_state, effective_test_cmd, session_resumed=session_file is not None
                )
            else:
                prompt = prompts.resume_prompt_text(pre_state, session_resumed=session_file is not None)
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
            auto_compact_threshold = (
                min(opts.min_context_tokens, int(context_window * 0.85))
                if opts.min_context_tokens > 0
                else int(context_window * 0.85)
            )
            force_compact_threshold = int(context_window * 0.90)
            compact_instructions = (
                "Preserve exact TASKS.md task statuses, git branches/worktrees, pending merges, "
                "review findings, and remaining phase deliverables; drop verbose intermediate tool output."
            )
            auto_compaction_enabled = False
            client.set_auto_compaction(False)
            if resuming_existing and session_file is not None:
                initial_ctx = client.get_context_tokens()
                if initial_ctx:
                    max_context = max(max_context, initial_ctx)
                    if initial_ctx >= auto_compact_threshold:
                        client.set_auto_compaction(True)
                        auto_compaction_enabled = True
                        log(
                            f"[{test}/{cs_name}] resumed context {initial_ctx}/{context_window}; "
                            "re-enabled auto-compaction"
                        )
                    if initial_ctx >= force_compact_threshold:
                        log(
                            f"[{test}/{cs_name}] resumed context {initial_ctx}/{context_window} "
                            "near ceiling; compacting before turn 1"
                        )
                        if client.compact(compact_instructions):
                            new_ctx = client.get_context_tokens()
                            log(f"[{test}/{cs_name}] compaction complete (ctx={new_ctx})")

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
                    "length_truncated": result.length_truncated,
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
                trunc_s = " [stopReason=length]" if result.length_truncated else ""
                log(f"[{test}/{cs_name}] turn {turn_no} settled (ctx={ctx}){trunc_s}")

                state = probe_workspace(test, workdir)
                if _is_mission_complete(test, state):
                    log(f"[{test}/{cs_name}] mission complete after turn {turn_no}")
                    break
                if result.errors:
                    entry["status"] = "failed"
                    log(f"[{test}/{cs_name}] turn {turn_no} ended with engine errors; stopping")
                    break

                # Once context target is met (or near the window limit), re-enable auto-compaction
                # and trigger manual compaction if we are near the ceiling or hit stopReason=length.
                if not auto_compaction_enabled and (
                    (opts.min_context_tokens > 0 and max_context >= opts.min_context_tokens)
                    or (ctx is not None and ctx >= auto_compact_threshold)
                ):
                    client.set_auto_compaction(True)
                    auto_compaction_enabled = True
                    log(
                        f"[{test}/{cs_name}] context reached {ctx}/{context_window}; "
                        "re-enabled auto-compaction"
                    )
                if (ctx is not None and ctx >= force_compact_threshold) or result.length_truncated:
                    reason = "stopReason=length" if result.length_truncated else f"ctx={ctx}/{context_window}"
                    log(f"[{test}/{cs_name}] triggering manual compaction ({reason})")
                    if client.compact(compact_instructions):
                        after_ctx = client.get_context_tokens()
                        log(f"[{test}/{cs_name}] compaction complete (ctx={after_ctx})")
                    else:
                        entry["warnings"].append(f"turn {turn_no}: compaction failed ({reason})")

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
    if resuming_existing:
        entry["resume_duration_s"] = round((end_utc - now_utc).total_seconds(), 1)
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

    if entry["status"] == "ok" and not _is_mission_complete(test, final_state):
        missing = _missing_deliverables(test, final_state)
        msg = "mission incomplete: " + (", ".join(missing) or "deliverables missing")
        entry["status"] = "incomplete"
        entry["warnings"].append(msg)
        log(f"[{test}/{cs_name}] {msg}")
    elif entry["status"] == "ok" and entry["warnings"]:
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
    ws = _effective_workspace_root(opts) / "pdf-selftest"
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
    p.add_argument(
        "--thinking",
        default=None,
        choices=("off", "minimal", "low", "medium", "high", "xhigh", "max"),
        help=(
            "pi thinking/reasoning level (default: $BENCH_THINKING or 'high'); "
            "the engine's chat template must accept the level"
        ),
    )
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
        "--workspace-root",
        default=None,
        help="run workspace root (default: $BENCH_WORKSPACE or <output-dir or cwd>/benchmark)",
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
    p.add_argument(
        "--clean",
        action="store_true",
        help="delete run workspace automatically after finishing (exported artifacts & summary are kept)",
    )
    p.add_argument(
        "--keep-workspace",
        "--no-clean",
        dest="keep_workspace",
        action="store_true",
        help="keep the run workspace without prompting for cleanup on success",
    )
    p.add_argument(
        "--resume",
        default=None,
        metavar="RUN_DIR|latest",
        help=(
            "resume an interrupted benchmark run directory (or 'latest' under --workspace-root); "
            "skips completed tests, preserves workspaces/worktrees, and repairs + continues the pi session "
            "(default: $BENCH_RESUME)"
        ),
    )
    p.add_argument(
        "--resume-fresh-session",
        action="store_true",
        help="with --resume, keep the existing workspace/git state but start a fresh pi session",
    )
    p.add_argument(
        "--vision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable/disable multimodal image input in pi models.json (default: auto-detect from engine)",
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="pass --offline to pi even for the text benchmark (disables online literature research)",
    )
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
        "thinking",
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
    if args.resume is not None:
        opts.resume = args.resume
    opts.max_turns = args.max_turns
    opts.turn_timeout_s = args.turn_timeout
    opts.stub_pi = args.stub_pi
    opts.skip_venv = args.skip_venv
    opts.skip_metrics = args.skip_metrics
    opts.skip_referee = args.skip_referee
    opts.clean_workspace = args.clean
    opts.keep_workspace = args.keep_workspace
    if args.vision is not None:
        opts.vision = args.vision
    if args.offline:
        opts.offline = True
    opts.resume_fresh_session = args.resume_fresh_session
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

    ws_root = _effective_workspace_root(opts)
    resuming = bool(opts.resume)
    prior_summary: dict[str, Any] = {}
    if opts.resume:
        root = resolve_resume_dir(opts.resume, ws_root)
        stamp = root.name
        existing_summary_path = root / "run-summary.json"
        if existing_summary_path.is_file():
            try:
                loaded = json.loads(existing_summary_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    prior_summary = loaded
            except (OSError, ValueError):
                prior_summary = {}
        if (
            args.config_set is None
            and not opts.config_sets
            and isinstance(prior_summary.get("config_sets"), list)
        ):
            valid_sets = [n for n in prior_summary["config_sets"] if isinstance(n, str)]
            if valid_sets:
                opts.config_sets = tuple(valid_sets)
        config_sets = [config_set_by_name(n) for n in (opts.config_sets or [cs.name for cs in CONFIG_SETS])]
        if args.test is None:
            prior_tests_opt = (prior_summary.get("options") or {}).get("tests")
            if isinstance(prior_tests_opt, list):
                valid_tests = tuple(t for t in prior_tests_opt if t in TESTS_ORDER)
                if valid_tests:
                    opts.tests = valid_tests
            else:
                # Older run killed before run-summary.json existed: if only `text` exists on disk
                # (since default order runs `code` first), infer `("text",)`.
                has_code = any((root / cs.name / "code").exists() for cs in config_sets)
                has_text = any((root / cs.name / "text").exists() for cs in config_sets)
                if has_text and not has_code:
                    opts.tests = ("text",)
    else:
        config_sets = [config_set_by_name(n) for n in (opts.config_sets or [cs.name for cs in CONFIG_SETS])]
        stamp = _utcnow().strftime("%Y%m%dT%H%M%SZ")
        root = ws_root / stamp
        root.mkdir(parents=True, exist_ok=True)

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
    supports_vision = (
        opts.vision if opts.vision is not None else (engine.supports_vision if engine else False)
    )

    agent_dir = root / "agent-dir"
    pi_runner.setup_agent_dir(
        agent_dir,
        base_url=engine.base_url if engine else opts.base_url,
        model_id=model_id,
        context_window=context_window,
        subagent_ext_src=Path(__file__).resolve().parent / "subagent_ext",
        supports_vision=supports_vision,
    )
    session_dir = root / "sessions"

    harness_log = root / "harness.log"

    def log(msg: str) -> None:
        line = f"{_utcnow().isoformat(timespec='seconds')} {msg}"
        with harness_log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if not opts.quiet:
            print(line, flush=True)

    prior_test_entries = [
        e
        for e in (prior_summary.get("tests") or [])
        if isinstance(e, dict) and e.get("config_set") and e.get("test")
    ]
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
            else prior_summary.get("engine")
        ),
        "config_sets": [cs.name for cs in config_sets],
        "tests": list(prior_test_entries),
        "options": {
            "tests": list(opts.tests),
            "max_turns": opts.max_turns,
            "min_context_tokens": opts.min_context_tokens,
            "stub_pi": opts.stub_pi,
            "skip_metrics": opts.skip_metrics,
            "repo": opts.repo,
            "repo_ref": opts.repo_ref,
            "test_cmd": opts.test_cmd,
            "thinking": opts.thinking,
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

    if resuming:
        log(f"=== resuming run {stamp} ({root}) ===")
    # Persist initial summary early so interrupted runs always record their options.
    _save_summary()

    for cs in config_sets:
        for test in opts.tests:
            existing_idx: int | None = None
            existing_entry: dict[str, Any] | None = None
            for idx, item in enumerate(summary["tests"]):
                if item.get("config_set") == cs.name and item.get("test") == test:
                    existing_idx = idx
                    existing_entry = item
            if (
                resuming
                and existing_entry is not None
                and existing_entry.get("status") in ("ok", "ok-with-warnings")
            ):
                log(f"=== {cs.name}/{test}: already {existing_entry['status']}, skipping (resume) ===")
                continue
            expected_dir = root / cs.name / test / ("repo" if test == "code" else "workspace")
            is_existing = resuming and (expected_dir / ".git").exists()
            log(f"=== {cs.name}/{test}: {'resuming' if is_existing else 'starting'} ===")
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
                context_window=context_window,
                resume=resuming,
                prior_entry=existing_entry,
            )
            if existing_idx is not None:
                summary["tests"][existing_idx] = entry
            else:
                summary["tests"].append(entry)
            _save_summary()
            log(f"=== {cs.name}/{test}: {entry['status']} ({entry.get('duration_s', '?')}s) ===")

    _save_summary()

    all_ok = bool(summary["tests"]) and all(
        e["status"] in ("ok", "ok-with-warnings") for e in summary["tests"]
    )
    deleted_workspace = False
    if opts.clean_workspace:
        shutil.rmtree(root, ignore_errors=True)
        deleted_workspace = True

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
    print(f"  workspace: {root}{' (deleted)' if deleted_workspace else ''}")
    print(f"  run summary: {keep_dir / f'run-summary-{stamp}.json'}")

    if not all_ok and not deleted_workspace:
        print(f"  resume with: uv run python tests/benchmark/run_benchmark.py --resume {root}")
    elif (
        all_ok and not deleted_workspace and _should_prompt_cleanup(opts) and _prompt_cleanup_workspace(root)
    ):
        shutil.rmtree(root, ignore_errors=True)
        print(f"  cleaned workspace: {root} (exported artifacts & metrics kept)")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
