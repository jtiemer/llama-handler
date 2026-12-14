"""Pi RPC driver, agent-dir setup, and live-engine detection for the benchmark.

Speaks pi's RPC protocol (one JSON object per line over stdin/stdout, strict
LF framing, responses matched by `id`, turn lifecycle closed by
`agent_settled`). All pi invocations are headless and unattended:
`--mode rpc --offline --no-mcp -a`, with an isolated agent dir so model
provider, settings, subagent definitions, and the vendored subagent extension
are deterministic and inherited by spawned children via `PI_CODING_AGENT_DIR`.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from llama_handler.common import TARGETS, die
from llama_handler.container import container_info
from llama_handler.engines import detect_live_engine, get_radiance_api_key

from .config import BenchmarkOptions, ConfigSet
from .prompts import AGENT_DEFS

#: Tool allowlist for the benchmark agent (pi builtin tool names).
BENCH_TOOLS: list[str] = ["read", "bash", "edit", "write", "grep", "find", "ls"]

#: Read-only tool allowlist for the fresh-context referee agent.
READ_ONLY_TOOLS: list[str] = ["read", "grep", "find", "ls", "bash"]

#: Fallback context window when neither engine exposes `/props` n_ctx.
FALLBACK_CONTEXT_WINDOW = 200_000


# ---------------------------------------------------------------------------
# Live engine detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EngineInfo:
    engine: str  # "radiance" | "llama"
    target: str | None  # TARGETS key; None when reachable but unmanaged
    container: str | None
    model_id: str
    context_window: int
    base_url: str
    supports_vision: bool = False


def _get_json(url: str, timeout: float, *, api_key: str | None = None) -> Any:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _is_container_running(container_name: str) -> bool:
    info = container_info(container_name)
    return bool(info and info.get("State", {}).get("Running"))


def detect_engine(base_url: str, *, timeout: float = 30.0) -> EngineInfo:
    """Probe the local engine: signature, served model id, context window, container."""
    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    host = parsed.hostname or "127.0.0.1"
    scheme = parsed.scheme or "http"
    port = parsed.port or (443 if scheme == "https" else 80)
    base = f"{scheme}://{host}:{port}"
    api_key = get_radiance_api_key()

    sig = detect_live_engine(host, port, api_key=api_key)
    if sig is None:
        die(
            f"no engine responding at {base} (checked /admin/fleet, /v1/models, /health).\n"
            "Hint: start the engine first (e.g. `llama-handler use radiance`)."
        )

    try:
        models_resp = _get_json(f"{base}/v1/models", timeout, api_key=api_key)
    except (OSError, ValueError) as exc:
        die(f"failed to query {base}/v1/models: {exc}")
    data = models_resp.get("data") if isinstance(models_resp, dict) else None
    models_list = [
        m for m in (data or []) if isinstance(m, dict) and isinstance(m.get("id"), str) and m.get("id")
    ]
    if not models_list:
        die(f"GET {base}/v1/models returned no models")
    model_id = str(models_list[0]["id"])

    context_window = FALLBACK_CONTEXT_WINDOW
    found_ctx = False
    supports_vision = False
    try:
        props = _get_json(f"{base}/props", timeout, api_key=api_key)
        n_ctx = (
            (props.get("default_generation_settings") or {}).get("n_ctx") if isinstance(props, dict) else None
        )
        if isinstance(n_ctx, int) and not isinstance(n_ctx, bool) and n_ctx > 0:
            context_window = n_ctx
            found_ctx = True
        if isinstance(props, dict):
            modalities = props.get("modalities")
            if isinstance(modalities, dict) and modalities.get("vision") is True:
                supports_vision = True
    except (OSError, ValueError):
        pass  # engine without /props: fall back

    if not supports_vision:
        first_model = models_list[0]
        caps = first_model.get("capabilities")
        mods = first_model.get("modalities") or first_model.get("input_modalities")
        if (
            (isinstance(caps, dict) and caps.get("vision") is True)
            or (isinstance(mods, dict) and mods.get("vision") is True)
            or (isinstance(mods, list) and "image" in mods)
        ):
            supports_vision = True

    if not found_ctx:
        for key in ("max_model_len", "context_length", "n_ctx"):
            val = models_list[0].get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                context_window = val
                break

    target: str | None = None
    candidates = ("radiance",) if sig == "radiance" else ("llama-rocm", "llama-vulkan")
    for candidate in candidates:
        if _is_container_running(TARGETS[candidate]["container"]):
            target = candidate
            break

    return EngineInfo(
        engine=sig,
        target=target,
        container=TARGETS[target]["container"] if target else None,
        model_id=model_id,
        context_window=context_window,
        base_url=base,
        supports_vision=supports_vision,
    )


# ---------------------------------------------------------------------------
# Agent dir setup (models.json, settings.json, extensions, agent defs)
# ---------------------------------------------------------------------------


def setup_agent_dir(
    agent_dir: Path,
    *,
    base_url: str,
    model_id: str,
    context_window: int,
    subagent_ext_src: Path,
    supports_vision: bool = False,
) -> None:
    """Write a fully deterministic pi agent dir for the benchmark."""
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "agents").mkdir(exist_ok=True)
    (agent_dir / "extensions").mkdir(exist_ok=True)

    provider_base = base_url.rstrip("/")
    if not provider_base.endswith("/v1"):
        provider_base += "/v1"
    api_key = get_radiance_api_key()
    max_tokens = min(16_384, max(1, context_window))
    input_modalities = ["text", "image"] if supports_vision else ["text"]
    models_json = {
        "providers": {
            "bench": {
                "name": "llama-handler benchmark (local engine)",
                "baseUrl": provider_base,
                "api": "openai-completions",
                "apiKey": api_key or "not-required",
                "compat": {"supportsUsageInStreaming": True},
                "models": [
                    {
                        "id": model_id,
                        "name": f"{model_id} (local benchmark)",
                        "reasoning": True,
                        "input": input_modalities,
                        "contextWindow": context_window,
                        "maxTokens": max_tokens,
                        "cost": {"input": 0.0, "output": 0.0, "cacheRead": 0.0, "cacheWrite": 0.0},
                    }
                ],
            }
        }
    }
    models_path = agent_dir / "models.json"
    models_path.write_text(json.dumps(models_json, indent=2) + "\n", encoding="utf-8")
    if api_key:
        models_path.chmod(0o600)

    settings_json = {"defaultTools": BENCH_TOOLS}
    (agent_dir / "settings.json").write_text(json.dumps(settings_json, indent=2) + "\n", encoding="utf-8")

    ext_dst = agent_dir / "extensions" / "subagent"
    if ext_dst.exists():
        shutil.rmtree(ext_dst)
    shutil.copytree(subagent_ext_src, ext_dst)

    for name, content in AGENT_DEFS.items():
        (agent_dir / "agents" / name).write_text(content, encoding="utf-8")

    # Sanity: the patched extension must be present and patched.
    patched = (ext_dst / "index.ts").read_text(encoding="utf-8")
    if "PI_BENCH_MAX_CONCURRENCY" not in patched:
        die(f"vendored subagent extension is not patched: {ext_dst / 'index.ts'}")


def pi_env(agent_dir: Path, config_set: ConfigSet) -> dict[str, str]:
    """Environment for pi (and its children): deterministic agent dir + parallelism."""
    env = dict(os.environ)
    env["PI_CODING_AGENT_DIR"] = str(agent_dir)
    env["PI_BENCH_MAX_CONCURRENCY"] = str(config_set.parallelism)
    env["PI_BENCH_MAX_TASKS"] = str(config_set.max_tasks)
    env["PI_BENCH_REMIND_TASKS"] = "1"
    return env


def build_pi_cmd(
    opts: BenchmarkOptions,
    *,
    agent_dir: Path,
    session_dir: Path,
    run_name: str,
    model_id: str,
    stub_pi_path: Path | None = None,
    tools: list[str] | None = None,
    session_file: Path | None = None,
    offline: bool = True,
) -> list[str]:
    if stub_pi_path is not None:
        return [sys.executable, str(stub_pi_path)]
    cmd = [
        opts.pi_bin,
        "--agent-dir",
        str(agent_dir),
        "--session-dir",
        str(session_dir),
        "--mode",
        "rpc",
        "--name",
        run_name,
        "--provider",
        "bench",
        "--model",
        model_id,
        "--thinking",
        opts.thinking,
        "-a",
        "--no-mcp",
    ]
    if offline:
        cmd.append("--offline")
    if session_file is not None:
        cmd.extend(["--session", str(session_file)])
    if tools:
        cmd.extend(["--tools", ",".join(tools)])
    return cmd


# ---------------------------------------------------------------------------
# Session discovery & dangling-tool-call repair (for `--resume`)
# ---------------------------------------------------------------------------


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def find_session_for_run(session_dir: Path, *, run_name: str, workdir: Path) -> Path | None:
    """Locate the newest pi session JSONL in `session_dir` matching `run_name` or `workdir`."""
    if not session_dir.is_dir():
        return None
    try:
        target_cwd = str(workdir.resolve())
    except OSError:
        target_cwd = str(workdir)

    candidates = sorted(
        (p for p in session_dir.glob("*.jsonl") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    cwd_fallback: Path | None = None
    for path in candidates:
        matched_cwd = False
        try:
            with path.open(encoding="utf-8", errors="replace") as fh:
                for idx, raw_line in enumerate(fh):
                    if idx >= 12:
                        break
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
                    if etype == "session_info" and obj.get("name") == run_name:
                        return path
                    if etype == "session" and isinstance(obj.get("cwd"), str):
                        try:
                            sess_cwd = str(Path(obj["cwd"]).resolve())
                        except OSError:
                            sess_cwd = obj["cwd"]
                        if sess_cwd == target_cwd:
                            matched_cwd = True
        except OSError:
            continue
        if matched_cwd and cwd_fallback is None:
            cwd_fallback = path
    return cwd_fallback


def repair_session_file(session_path: Path) -> dict[str, Any]:
    """Ensure a pi v3 session JSONL is clean and has no unanswered trailing tool calls.

    If a previous run was killed mid-tool-call, the session ends with an assistant
    `toolCall` without a matching `toolResult`, which OpenAI-compatible engines
    reject with HTTP 400 when a new user prompt is sent. This strips any partial
    trailing line and appends synthetic error `toolResult` entries chained onto
    the leaf entry id so `--session` resumes cleanly.
    """
    raw_lines = session_path.read_text(encoding="utf-8", errors="replace").splitlines()
    entries: list[tuple[str, dict[str, Any]]] = []
    truncated_lines = 0
    for idx, raw in enumerate(raw_lines):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError:
            # Drop corrupt/partial trailing lines left by an abrupt kill.
            if idx == len(raw_lines) - 1:
                truncated_lines += 1
                continue
            raise
        if isinstance(obj, dict):
            entries.append((stripped, obj))

    start_utc: datetime | None = None
    for _, obj in entries[:3]:
        if obj.get("type") == "session":
            start_utc = _parse_iso_utc(obj.get("timestamp"))
            if start_utc is not None:
                break

    # Walk backward from the end over toolResult entries until the preceding
    # assistant message (stopping if a user message is encountered first).
    answered_ids: set[str] = set()
    dangling_calls: list[tuple[str, str]] = []
    for _, obj in reversed(entries):
        if obj.get("type") != "message":
            continue
        msg = obj.get("message")
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "toolResult":
            tcid = msg.get("toolCallId")
            if isinstance(tcid, str) and tcid:
                answered_ids.add(tcid)
            continue
        if role == "assistant":
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict) or block.get("type") != "toolCall":
                        continue
                    tcid = block.get("id")
                    tname = str(block.get("name") or "tool")
                    if isinstance(tcid, str) and tcid and tcid not in answered_ids:
                        dangling_calls.append((tcid, tname))
            break
        break

    repaired_ids: list[str] = []
    new_lines: list[str] = []
    if dangling_calls:
        used_ids = {str(obj["id"]) for _, obj in entries if isinstance(obj.get("id"), str)}
        parent_id: str | None = None
        for _, obj in reversed(entries):
            if isinstance(obj.get("id"), str):
                parent_id = obj["id"]
                break
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        now_ms = int(now_dt.timestamp() * 1000)
        for tcid, tname in dangling_calls:
            entry_id = secrets.token_hex(4)
            while entry_id in used_ids:
                entry_id = secrets.token_hex(4)
            used_ids.add(entry_id)
            synthetic = {
                "type": "message",
                "id": entry_id,
                "parentId": parent_id,
                "timestamp": now_iso,
                "message": {
                    "role": "toolResult",
                    "toolCallId": tcid,
                    "toolName": tname,
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Interrupted: the previous benchmark process terminated while this tool "
                                "call was executing. Inspect git status/log, worktrees, and TASKS.md to "
                                "verify what already completed, then continue."
                            ),
                        }
                    ],
                    "isError": True,
                    "durationMs": 0,
                    "timestamp": now_ms,
                },
            }
            new_lines.append(json.dumps(synthetic, separators=(",", ":")))
            parent_id = entry_id
            repaired_ids.append(tcid)

    if truncated_lines or new_lines:
        out_lines = [line for line, _ in entries] + new_lines
        fd, tmp_name = tempfile.mkstemp(prefix=".repair-", suffix=".jsonl", dir=str(session_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(out_lines) + "\n")
            os.replace(tmp_name, session_path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    return {
        "start_utc": start_utc,
        "truncated_lines": truncated_lines,
        "repaired_tool_calls": repaired_ids,
    }


# ---------------------------------------------------------------------------
# RPC client
# ---------------------------------------------------------------------------


class PiRpcError(RuntimeError):
    """pi process died, timed out, or reported a fatal condition."""


@dataclass
class TurnResult:
    settled: bool = False
    aborted: bool = False
    length_truncated: bool = False
    events: int = 0
    errors: list[str] = field(default_factory=list)


class PiRpcClient:
    """Minimal RPC driver: request/response by id + event stream until settled."""

    def __init__(
        self,
        cmd: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
        transcript: Path,
        stderr_log: Path,
        turn_timeout_s: float,
        verbose: bool = True,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._cmd = cmd
        self._cwd = cwd
        self._env = env
        self._transcript = transcript
        self._stderr_log = stderr_log
        self._turn_timeout_s = turn_timeout_s
        self._verbose = verbose
        self._on_event = on_event
        self._proc: subprocess.Popen[bytes] | None = None
        self._events: queue.Queue[Any] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._req_seq = 0
        self._last_context_tokens: int | None = None
        self._stderr_fh = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        self._transcript.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_fh = self._stderr_log.open("ab")
        self._proc = subprocess.Popen(  # noqa: S603
            self._cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fh,
            cwd=str(self._cwd),
            env=self._env,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
        finally:
            if self._reader is not None:
                self._reader.join(timeout=5)
                self._reader = None
            if self._stderr_fh is not None:
                self._stderr_fh.close()
                self._stderr_fh = None
            self._proc = None

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            with self._transcript.open("a", encoding="utf-8") as tf:
                for raw_line in self._proc.stdout:
                    line = raw_line.rstrip(b"\r\n")
                    if not line.strip():
                        continue
                    text = line.decode("utf-8", errors="replace")
                    tf.write(text + "\n")
                    tf.flush()
                    try:
                        self._events.put(json.loads(line.decode("utf-8")))
                    except (ValueError, UnicodeDecodeError):
                        self._events.put({"type": "_unparsed", "line": text})
        finally:
            self._events.put(None)  # EOF sentinel

    # -- primitives ----------------------------------------------------------

    def _next_id(self) -> str:
        self._req_seq += 1
        return f"bench-{self._req_seq}"

    def _send(self, obj: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
        self._proc.stdin.flush()

    def _notify_observer(self, obj: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        with contextlib.suppress(Exception):
            self._on_event(obj)

    def _log_event(self, obj: dict[str, Any]) -> None:
        self._notify_observer(obj)
        if not self._verbose:
            return
        etype = str(obj.get("type", "?"))
        if etype in {
            "agent_start",
            "turn_start",
            "turn_end",
            "agent_end",
            "agent_settled",
            "auto_retry_end",
            "extension_error",
            "compaction_start",
            "compaction_end",
            "manual_compaction_start",
            "manual_compaction_end",
        }:
            extra = ""
            if etype == "agent_settled":
                extra = f" aborted={obj.get('aborted')}"
            elif etype == "auto_retry_end" and obj.get("success") is False:
                extra = " FAILED"
            print(f"    [pi] {etype}{extra}", flush=True)

    def _pump(self, deadline: float, want_response_id: str | None = None) -> dict[str, Any] | None:
        """Consume events until the wanted response arrives, deadline hits, or EOF."""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                obj = self._events.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                if self._proc is not None and self._proc.poll() is not None and self._events.empty():
                    raise PiRpcError(
                        f"pi process exited (rc={self._proc.returncode}); see {self._stderr_log}"
                    ) from None
                continue
            if obj is None:  # EOF
                raise PiRpcError(f"pi closed stdout; see {self._stderr_log} and {self._transcript}")
            if (
                want_response_id is not None
                and obj.get("type") == "response"
                and obj.get("id") == want_response_id
            ):
                return obj
            self._log_event(obj)
            if obj.get("type") == "_unparsed":
                continue

    def command(self, type_: str, *, timeout: float | None = None, **args: Any) -> dict[str, Any]:
        rid = self._next_id()
        self._send({"id": rid, "type": type_, **args})
        deadline = time.monotonic() + (timeout if timeout is not None else self._turn_timeout_s)
        resp = self._pump(deadline, want_response_id=rid)
        if resp is None:
            raise PiRpcError(f"RPC command '{type_}' timed out after {timeout or self._turn_timeout_s}s")
        if resp.get("success") is False:
            raise PiRpcError(f"RPC command '{type_}' failed: {resp.get('error') or resp.get('data')}")
        return resp

    # -- turn driving ---------------------------------------------------------

    def _record_turn_event(self, obj: dict[str, Any], result: TurnResult) -> None:
        result.events += 1
        self._log_event(obj)
        etype = obj.get("type")
        if etype == "agent_settled":
            result.settled = True
            result.aborted = bool(obj.get("aborted"))
        elif etype == "auto_retry_end" and obj.get("success") is False:
            result.errors.append("auto-retry gave up (model API failure)")
        elif etype == "turn_end":
            # pi settles error turns normally (stopReason=error); surface them so the
            # orchestrator can fail fast instead of looping on empty turns.
            msg = obj.get("message") or {}
            stop_reason = msg.get("stopReason")
            if stop_reason == "error":
                detail = str(msg.get("errorMessage") or "turn ended with an error").strip()
                result.errors.append(f"turn ended with engine error: {detail}")
            elif stop_reason == "length":
                result.length_truncated = True
        elif etype == "extension_error":
            result.errors.append(f"extension error: {obj.get('error') or obj.get('message') or obj}")

    def send_prompt(self, message: str, *, timeout: float | None = None) -> TurnResult:
        """Send a prompt, then wait for both prompt ack and turn settlement (`agent_settled`).

        Handles events arriving before or interleaved with the `prompt` response so
        `agent_settled` and error events are never dropped.
        """
        timeout = timeout if timeout is not None else self._turn_timeout_s
        ack_timeout = min(timeout, 120.0)
        rid = self._next_id()
        self._send({"id": rid, "type": "prompt", "message": message})

        now = time.monotonic()
        ack_deadline = now + ack_timeout
        turn_deadline = now + timeout
        acked = False
        result = TurnResult()

        while True:
            now = time.monotonic()
            if not acked and now >= ack_deadline:
                if result.settled:
                    return result
                raise PiRpcError(f"RPC command 'prompt' timed out after {ack_timeout}s")
            remaining = turn_deadline - now
            if remaining <= 0:
                if result.settled:
                    return result
                result.errors.append(f"turn did not settle within {timeout}s")
                return result
            wait_limit = remaining if acked else min(remaining, ack_deadline - now)
            try:
                obj = self._events.get(timeout=min(max(wait_limit, 0.001), 1.0))
            except queue.Empty:
                if self._proc is not None and self._proc.poll() is not None and self._events.empty():
                    if not acked and not result.settled:
                        raise PiRpcError(
                            f"pi process exited (rc={self._proc.returncode}); see {self._stderr_log}"
                        ) from None
                    result.errors.append(
                        f"pi process exited (rc={self._proc.returncode}) before agent_settled"
                    )
                    return result
                continue
            if obj is None:
                if not acked and not result.settled:
                    raise PiRpcError(f"pi closed stdout; see {self._stderr_log} and {self._transcript}")
                if not result.settled:
                    result.errors.append("pi closed stdout before agent_settled")
                return result
            if obj.get("type") == "response" and obj.get("id") == rid:
                if obj.get("success") is False:
                    raise PiRpcError(f"RPC command 'prompt' failed: {obj.get('error') or obj.get('data')}")
                acked = True
                if result.settled:
                    return result
                continue
            self._record_turn_event(obj, result)
            if result.settled and acked:
                return result

    def wait_for_settled(self, timeout: float) -> TurnResult:
        result = TurnResult()
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                result.errors.append(f"turn did not settle within {timeout}s")
                return result
            try:
                obj = self._events.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                if self._proc is not None and self._proc.poll() is not None and self._events.empty():
                    result.errors.append(
                        f"pi process exited (rc={self._proc.returncode}) before agent_settled"
                    )
                    return result
                continue
            if obj is None:
                result.errors.append("pi closed stdout before agent_settled")
                return result
            self._record_turn_event(obj, result)
            if result.settled:
                return result

    def get_context_tokens(self, *, timeout: float = 60.0) -> int | None:
        """Authoritative context size via get_session_stats (None when unavailable)."""
        try:
            resp = self.command("get_session_stats", timeout=timeout)
        except PiRpcError:
            return None
        data = resp.get("data") or {}
        usage = data.get("contextUsage") or {}
        tokens = usage.get("tokens")
        if isinstance(tokens, int) and not isinstance(tokens, bool):
            self._last_context_tokens = tokens
            return tokens
        return self._last_context_tokens

    def get_last_assistant_text(self, *, timeout: float = 60.0) -> str | None:
        """Fetch the last assistant message text via RPC (None when unavailable)."""
        try:
            resp = self.command("get_last_assistant_text", timeout=timeout)
        except PiRpcError:
            return None
        data = resp.get("data") or {}
        text = data.get("text")
        return text if isinstance(text, str) else None

    def set_auto_compaction(self, enabled: bool) -> None:
        # Start with compaction disabled so context grows past --min-context, then
        # re-enable once the target is met or context nears the model window.
        try:
            self.command("set_auto_compaction", timeout=30.0, enabled=enabled)
        except PiRpcError as exc:
            print(f"    [pi] warning: set_auto_compaction({enabled}) failed: {exc}", flush=True)

    def compact(self, custom_instructions: str | None = None, *, timeout: float = 300.0) -> bool:
        """Trigger manual RPC compaction to reclaim context window headroom."""
        args: dict[str, Any] = {}
        if custom_instructions:
            args["customInstructions"] = custom_instructions
        try:
            self.command("compact", timeout=timeout, **args)
            return True
        except PiRpcError as exc:
            print(f"    [pi] warning: compact failed: {exc}", flush=True)
            return False

    def abort(self) -> None:
        with contextlib.suppress(PiRpcError):
            self.command("abort", timeout=30.0)
