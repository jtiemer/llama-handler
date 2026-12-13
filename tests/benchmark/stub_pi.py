#!/usr/bin/env python3
"""Stub pi RPC peer for benchmark smoke tests.

Speaks just enough of pi's RPC protocol to exercise the harness plumbing
(request/response by id, event stream ending in `agent_settled`,
get_session_stats context growth, set_auto_compaction) without a model. It
also simulates minimal workspace side effects (TASKS.md checkbox progression,
a handoff doc, chapters, a placeholder PDF, BENCHMARK_SUMMARY.md) so the
orchestrator's state probes are exercised end to end.

Enabled via `run_benchmark.main(["--stub-pi", ...])`; the test mode is read
from the `BENCH_TEST` environment variable set by the orchestrator.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

TURN_DELAY_S = float(os.environ.get("BENCH_STUB_TURN_DELAY", "0.2"))
TEST = os.environ.get("BENCH_TEST", "code")
ROLE = os.environ.get("BENCH_ROLE", "worker")
PROMPT_COUNT = 0
LAST_ASSISTANT = "stub: mission acknowledged"


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _respond(rid: str, command: str, data: dict | None = None, success: bool = True) -> None:
    _emit({"id": rid, "type": "response", "command": command, "success": success, "data": data or {}})


def _events_for_turn() -> None:
    global LAST_ASSISTANT
    step = max(TURN_DELAY_S / 8.0, 0.005)
    _emit({"type": "agent_start"})
    time.sleep(step)
    _emit({"type": "turn_start"})
    time.sleep(step)
    if ROLE == "referee":
        LAST_ASSISTANT = (
            f"# Referee Assessment — {TEST} Benchmark (stub)\n\n"
            "## Overall Verdict & Score\n\n"
            "Conditional Pass — 7/10 (stub smoke assessment).\n\n"
            "## What Was Done Well\n\n"
            "- Artifacts and structure present for comparison.\n\n"
            "## Defects, Gaps & Weaknesses\n\n"
            "1. Minor: simulated stub output only.\n"
        )
        _emit({"type": "message_start", "message": {"role": "assistant"}})
        _emit(
            {
                "type": "message_end",
                "message": {"role": "assistant", "content": [{"type": "text", "text": LAST_ASSISTANT}]},
            }
        )
    else:
        _emit({"type": "message_start", "message": {"role": "assistant"}})
        for i in range(3):
            time.sleep(step)
            _emit(
                {
                    "type": "message_update",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"stub chunk {i}"}],
                    },
                    "usage": {"input": 5000 + i * 100, "output": 100 + i, "cacheRead": 0, "cacheWrite": 0},
                }
            )
        _emit({"type": "message_end", "message": {"role": "assistant"}})
        if TEST == "code" and PROMPT_COUNT == 1:
            now_ms = int(time.time() * 1000)
            _emit(
                {
                    "type": "tool_execution_end",
                    "toolName": "subagent",
                    "toolCallId": "stub-call-worker-1",
                    "timestamp": now_ms,
                    "result": {
                        "content": [{"type": "text", "text": "STATUS: DONE"}],
                        "details": {
                            "mode": "single",
                            "isError": False,
                            "results": [
                                {
                                    "agent": "worker",
                                    "status": "completed",
                                    "task": (
                                        "# Subagent handoff — T2.1: Stub task\n\nImplement T2.1 in worktree."
                                    ),
                                    "messages": [
                                        {
                                            "role": "assistant",
                                            "content": [
                                                {
                                                    "type": "text",
                                                    "text": (
                                                        "1. STATUS: DONE\n"
                                                        "2. Changes: stub edit\n"
                                                        "3. Verification: pytest passed"
                                                    ),
                                                }
                                            ],
                                        }
                                    ],
                                    "stderr": "",
                                    "usage": {"turns": 1, "input": 1200, "output": 200},
                                }
                            ],
                        },
                    },
                }
            )
            _emit(
                {
                    "type": "tool_execution_end",
                    "toolName": "subagent",
                    "toolCallId": "stub-call-reviewer-1",
                    "timestamp": now_ms + 1000,
                    "result": {
                        "content": [{"type": "text", "text": "VERDICT: APPROVED"}],
                        "details": {
                            "mode": "single",
                            "isError": False,
                            "results": [
                                {
                                    "agent": "reviewer",
                                    "status": "completed",
                                    "task": "Adversarial review for T2.1: inspect diff and run tests.",
                                    "messages": [
                                        {
                                            "role": "assistant",
                                            "content": [
                                                {
                                                    "type": "text",
                                                    "text": (
                                                        "VERDICT: APPROVED\n\n"
                                                        "**Good:** Scoped diff and passing tests.\n"
                                                        "**Bad:** None (simulated)."
                                                    ),
                                                }
                                            ],
                                        }
                                    ],
                                    "stderr": "",
                                    "usage": {"turns": 1, "input": 900, "output": 150},
                                }
                            ],
                        },
                    },
                }
            )
    time.sleep(step)
    _emit({"type": "turn_end"})
    time.sleep(step)
    _emit({"type": "agent_end"})
    time.sleep(step)
    _emit({"type": "agent_settled", "aborted": False})


#: When `BENCH_STUB_DEFER_SUMMARY` is set, the stub delays
#: BENCHMARK_SUMMARY.md until prompt `SUMMARY_AFTER_PROMPT` so smoke runs
#: also exercise the orchestrator's verify/finalize turn phases.
DEFER_SUMMARY = bool(os.environ.get("BENCH_STUB_DEFER_SUMMARY"))
SUMMARY_AFTER_PROMPT = 5


def _summary_allowed() -> bool:
    return not DEFER_SUMMARY or PROMPT_COUNT >= SUMMARY_AFTER_PROMPT


def _tasks_md(done_ids: list[str], total_ids: list[str]) -> str:
    lines = ["# TASKS.md", "", f"Status: {'done' if len(done_ids) == len(total_ids) else 'in-progress'}", ""]
    lines.append("## Phase 2: stub-simulated work")
    lines.append("")
    for tid in total_ids:
        mark = "x" if tid in done_ids else " "
        lines.append(f"- [{mark}] {tid} stub task — acceptance criteria (simulated)")
    lines.append("")
    return "\n".join(lines)


def _simulate_side_effects() -> None:
    """Write the minimal workspace files the orchestrator's probes look for."""
    global PROMPT_COUNT
    PROMPT_COUNT += 1
    if ROLE == "referee":
        return
    cwd = Path.cwd()
    if TEST == "code":
        ids = ["T1.1", "T2.1", "T2.2"]
        done = ids[: max(0, PROMPT_COUNT)]
        (cwd / "TASKS.md").write_text(_tasks_md(done, ids), encoding="utf-8")
        handoff = cwd / "handoff"
        handoff.mkdir(exist_ok=True)
        (handoff / "t2-1-stub.md").write_text(
            "# Subagent handoff — T2.1 (stub)\n\nSTATUS: DONE (simulated)\n", encoding="utf-8"
        )
        if len(done) == len(ids) and _summary_allowed():
            (cwd / "BENCHMARK_SUMMARY.md").write_text(
                "# BENCHMARK_SUMMARY (stub)\n\nSimulated summary for plumbing smoke tests.\n",
                encoding="utf-8",
            )
    else:
        ids = ["T2.1", "T2.2"]
        done = ids[: max(0, PROMPT_COUNT - 1)]
        (cwd / "TASKS.md").write_text(_tasks_md(done, ids), encoding="utf-8")
        chapters = cwd / "chapters"
        chapters.mkdir(exist_ok=True)
        (chapters / f"aspect-{PROMPT_COUNT}.md").write_text(
            f"# Aspect {PROMPT_COUNT}\n\nStub chapter content (simulated).\n", encoding="utf-8"
        )
        if PROMPT_COUNT >= 2 and not (cwd / "main.md").exists():
            (cwd / "main.md").write_text("# Stub Review\n\nConsolidated stub review.\n", encoding="utf-8")
        if PROMPT_COUNT >= 2 and not (cwd / "review.pdf").exists():
            (cwd / "review.pdf").write_bytes(b"%PDF-1.4\n% stub placeholder (smoke test only)\n")
        if len(done) == len(ids) and _summary_allowed():
            (cwd / "BENCHMARK_SUMMARY.md").write_text(
                "# BENCHMARK_SUMMARY (stub)\n\nSimulated summary for plumbing smoke tests.\n",
                encoding="utf-8",
            )


def main() -> int:
    while True:
        line = sys.stdin.readline()
        if not line:
            return 0
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        rid = str(req.get("id", ""))
        cmd = str(req.get("type", ""))
        if cmd == "prompt":
            _respond(rid, "prompt", {"disposition": "started"})
            _simulate_side_effects()
            _events_for_turn()
        elif cmd == "get_state":
            _respond(rid, "get_state", {"model": {"id": "stub-model"}, "sessionId": "stub-session"})
        elif cmd == "get_session_stats":
            tokens = 6000 + 11_000 * PROMPT_COUNT
            _respond(
                rid,
                "get_session_stats",
                {
                    "contextUsage": {
                        "tokens": tokens,
                        "contextWindow": 200_000,
                        "percent": round(tokens / 2000),
                    },
                    "turns": PROMPT_COUNT,
                },
            )
        elif cmd in {
            "set_auto_compaction",
            "set_steering_mode",
            "set_follow_up_mode",
            "set_thinking_level",
            "compact",
        }:
            _respond(rid, cmd, {"ok": True})
        elif cmd == "abort":
            _respond(rid, "abort", {"aborted": True})
        elif cmd == "get_last_assistant_text":
            _respond(rid, "get_last_assistant_text", {"text": LAST_ASSISTANT})
        elif cmd == "get_available_models":
            _respond(rid, "get_available_models", {"models": [{"id": "stub-model"}]})
        else:
            _respond(rid, cmd, {"error": f"stub: unknown command '{cmd}'"}, success=False)


if __name__ == "__main__":
    raise SystemExit(main())
