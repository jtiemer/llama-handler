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
from llama_handler.engines import detect_live_engine

from .config import BenchmarkOptions, ConfigSet
from .prompts import AGENT_DEFS

#: Tool allowlist for the benchmark agent (pi builtin tool names).
BENCH_TOOLS: list[str] = ["read", "bash", "edit", "write", "grep", "find", "ls"]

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


def _get_json(url: str, timeout: float) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def detect_engine(base_url: str, *, timeout: float = 30.0) -> EngineInfo:
    """Probe the local engine: signature, served model id, context window, container."""
    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    base = f"{parsed.scheme}://{host}:{port}" if parsed.scheme else f"http://{host}:{port}"

    sig = detect_live_engine(host, port)
    if sig is None:
        die(
            f"no engine responding at {base} (checked /admin/fleet, /v1/models, /health).\n"
            "Hint: start the engine first (e.g. `llama-handler up radiance`)."
        )

    models_resp = _get_json(f"{base}/v1/models", timeout)
    ids = [
        m.get("id")
        for m in (models_resp.get("data") or [])
        if isinstance(m, dict) and isinstance(m.get("id"), str) and m.get("id")
    ]
    if not ids:
        die(f"GET {base}/v1/models returned no models")
    model_id = ids[0]

    context_window = FALLBACK_CONTEXT_WINDOW
    try:
        props = _get_json(f"{base}/props", timeout)
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        if isinstance(n_ctx, int) and n_ctx > 0:
            context_window = n_ctx
    except (OSError, ValueError):
        pass  # engine without /props: fall back

    target: str | None = None
    if sig == "radiance":
        candidate = "radiance"
    else:
        candidate = next(
            (
                t
                for t in ("llama-rocm", "llama-vulkan")
                if container_info(TARGETS[t]["container"]) is not None
            ),
            None,
        )
    if candidate is not None and container_info(TARGETS[candidate]["container"]) is not None:
        target = candidate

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
    models_json = {
        "providers": {
            "bench": {
                "name": "llama-handler benchmark (local engine)",
                "baseUrl": provider_base,
                "api": "openai-completions",
                "apiKey": "not-required",
                "compat": {"supportsUsageInStreaming": True},
                "models": [
                    {
                        "id": model_id,
                        "name": f"{model_id} (local benchmark)",
                        "reasoning": True,
                        "input": ["text"],
                        "contextWindow": context_window,
                        "maxTokens": 16_384,
                        "cost": {"input": 0.0, "output": 0.0, "cacheRead": 0.0, "cacheWrite": 0.0},
                    }
                ],
            }
        }
    }
    (agent_dir / "models.json").write_text(json.dumps(models_json, indent=2) + "\n", encoding="utf-8")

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
) -> list[str]:
    if stub_pi_path is not None:
        return [sys.executable, str(stub_pi_path)]
    return [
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
            bufsize=0,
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
            if self._stderr_fh is not None:
                self._stderr_fh.close()
                self._stderr_fh = None
            self._proc = None

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        buf = b""
        with self._transcript.open("a", encoding="utf-8") as tf:
            while True:
                chunk = self._proc.stdout.read(1)
                if not chunk:
                    break
                buf += chunk
                if not buf.endswith(b"\n"):
                    continue
                line = buf[:-1]
                buf = b""
                if not line.strip():
                    continue
                tf.write(line.decode("utf-8", errors="replace") + "\n")
                tf.flush()
                try:
                    self._events.put(json.loads(line.decode("utf-8")))
                except (ValueError, UnicodeDecodeError):
                    self._events.put({"type": "_unparsed", "line": line.decode("utf-8", errors="replace")})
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

    def send_prompt(self, message: str, *, timeout: float | None = None) -> TurnResult:
        """Send a prompt, then wait for the turn to settle (agent_settled)."""
        timeout = timeout if timeout is not None else self._turn_timeout_s
        self.command("prompt", timeout=min(timeout, 120.0), message=message)
        return self.wait_for_settled(timeout)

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
            result.events += 1
            self._log_event(obj)
            etype = obj.get("type")
            if etype == "agent_settled":
                result.settled = True
                result.aborted = bool(obj.get("aborted"))
                return result
            if etype == "auto_retry_end" and obj.get("success") is False:
                result.errors.append("auto-retry gave up (model API failure)")
            elif etype == "extension_error":
                result.errors.append(f"extension error: {obj.get('error') or obj.get('message') or obj}")

    def get_context_tokens(self, *, timeout: float = 60.0) -> int | None:
        """Authoritative context size via get_session_stats (None when unavailable)."""
        try:
            resp = self.command("get_session_stats", timeout=timeout)
        except PiRpcError:
            return None
        data = resp.get("data") or {}
        usage = data.get("contextUsage") or {}
        tokens = usage.get("tokens")
        if isinstance(tokens, int):
            self._last_context_tokens = tokens
            return tokens
        return self._last_context_tokens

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
