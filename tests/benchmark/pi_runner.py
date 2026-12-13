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
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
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
    try:
        props = _get_json(f"{base}/props", timeout, api_key=api_key)
        n_ctx = (
            (props.get("default_generation_settings") or {}).get("n_ctx") if isinstance(props, dict) else None
        )
        if isinstance(n_ctx, int) and not isinstance(n_ctx, bool) and n_ctx > 0:
            context_window = n_ctx
            found_ctx = True
    except (OSError, ValueError):
        pass  # engine without /props: fall back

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
                        "input": ["text"],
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
        "-a",
        "--no-mcp",
        "--offline",
    ]
    if tools:
        cmd.extend(["--tools", ",".join(tools)])
    return cmd


# ---------------------------------------------------------------------------
# RPC client
# ---------------------------------------------------------------------------


class PiRpcError(RuntimeError):
    """pi process died, timed out, or reported a fatal condition."""


@dataclass
class TurnResult:
    settled: bool = False
    aborted: bool = False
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
    ) -> None:
        self._cmd = cmd
        self._cwd = cwd
        self._env = env
        self._transcript = transcript
        self._stderr_log = stderr_log
        self._turn_timeout_s = turn_timeout_s
        self._verbose = verbose
        self._proc: subprocess.Popen[bytes] | None = None
        self._events: queue.Queue[Any] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._req_seq = 0
        self._last_context_tokens: int | None = None
        self._stderr_fh = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        self._transcript.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_fh = self._stderr_log.open("wb")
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

    def _log_event(self, obj: dict[str, Any]) -> None:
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
        # The benchmark WANTS context growth past 150k; compaction would
        # silently reset it. Best-effort: some pi versions reject the call.
        try:
            self.command("set_auto_compaction", timeout=30.0, enabled=enabled)
        except PiRpcError as exc:
            print(f"    [pi] warning: set_auto_compaction({enabled}) failed: {exc}", flush=True)

    def abort(self) -> None:
        with contextlib.suppress(PiRpcError):
            self.command("abort", timeout=30.0)
