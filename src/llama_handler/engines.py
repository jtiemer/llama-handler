"""Engine API adapters for llama.cpp (router mode) and Radiance (fleet mode)."""

from __future__ import annotations

import difflib
import os
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from llama_handler.common import DEFAULT_RADIANCE_API_KEY_ENV, die
from llama_handler.http_client import api_request, try_api


@dataclass
class ModelInfo:
    """Normalized model status row across llama.cpp and Radiance."""

    id: str
    # llama: loaded/sleeping/unloaded/loading/failed
    # radiance: resident/parked/cold/loading/waiting/failed
    status: str
    engine: str  # "llama" | "radiance"
    source: str = "-"
    sidecars: list[str] = field(default_factory=list)
    in_flight: int = 0
    waiting: int = 0
    max_in_flight: int | None = None
    max_num_seqs: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class BusyReport:
    """Result of checking whether a running server has active requests."""

    busy: bool
    in_flight: int
    waiting: int
    details: list[str] = field(default_factory=list)


def get_radiance_api_key() -> str | None:
    key = os.environ.get(DEFAULT_RADIANCE_API_KEY_ENV, "").strip()
    return key or None


def engine_webui_url(host: str, port: int, engine: str) -> str:
    """Return a browser Web UI URL using distinct loopback origins per engine.

    Browsers isolate HTTP caches and Service Workers by origin. Serving
    llama.cpp on ``http://127.0.0.1:<port>/`` and Radiance on
    ``http://localhost:<port>/`` prevents stale llama.cpp Service Workers from
    hijacking Radiance's dashboard when switching engines on a shared port.
    """
    if host in {"127.0.0.1", "localhost", "::1"}:
        ui_host = "localhost" if engine == "radiance" else "127.0.0.1"
    else:
        ui_host = host
    return f"http://{ui_host}:{port}/"


def detect_live_engine(
    host: str,
    port: int,
    api_key: str | None = None,
) -> str | None:
    """Detect whether `host:port` is serving Radiance (`"radiance"`) or llama.cpp (`"llama"`).

    Returns `None` if unreachable.
    """
    key = api_key if api_key is not None else get_radiance_api_key()
    # Radiance exposes GET /admin/fleet (loopback or API key) and /v1/models with owned_by=radiance.
    fleet = try_api(host, port, "GET", "/admin/fleet", timeout=3.0, quiet=True, api_key=key)
    if isinstance(fleet, dict) and isinstance(fleet.get("models"), list):
        return "radiance"

    models_resp = try_api(host, port, "GET", "/models", timeout=3.0, quiet=True, api_key=key)
    if isinstance(models_resp, dict) and isinstance(models_resp.get("data"), list):
        data = models_resp["data"]
        if any(isinstance(m, dict) and m.get("owned_by") == "radiance" for m in data):
            return "radiance"
        return "llama"

    # Fallback: /health distinguishes Radiance (dict with `models` or `in_flight`) from llama.cpp.
    health = try_api(host, port, "GET", "/health", timeout=3.0, quiet=True, api_key=key)
    if isinstance(health, dict):
        if "in_flight" in health or "models" in health:
            return "radiance"
        return "llama"
    return None


def wait_for_server(
    host: str,
    port: int,
    timeout: float = 30.0,
    api_key: str | None = None,
    is_alive: Callable[[], bool] | None = None,
) -> bool:
    """Poll `/health` until the server answers, the container exits, or `timeout` elapses."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if try_api(host, port, "GET", "/health", timeout=2.0, quiet=True, api_key=api_key) is not None:
            return True
        if is_alive is not None and not is_alive():
            return False
        time.sleep(1.0)
    return False


# ---------------------------------------------------------------------------
# Normalized model listing / resolution
# ---------------------------------------------------------------------------


def fetch_models_raw(
    host: str,
    port: int,
    engine: str,
    *,
    reload_config: bool = False,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    key = api_key if api_key is not None else get_radiance_api_key()
    if engine == "radiance":
        if reload_config:
            api_request(host, port, "POST", "/admin/reload", api_key=key)
        fleet = try_api(host, port, "GET", "/admin/fleet", quiet=True, api_key=key)
        if isinstance(fleet, dict) and isinstance(fleet.get("models"), list):
            return fleet["models"]
        resp = api_request(host, port, "GET", "/v1/models", api_key=key)
        data = resp.get("data", []) if isinstance(resp, dict) else []
        if not isinstance(data, list):
            die(f"unexpected /v1/models response: {resp}")
        return data

    # llama.cpp
    path = "/models?reload=1" if reload_config else "/models"
    resp = api_request(host, port, "GET", path)
    data = resp.get("data", []) if isinstance(resp, dict) else []
    if not isinstance(data, list):
        die(f"unexpected /models response: {resp}")
    return data


def normalize_models(raw_models: list[dict[str, Any]], engine: str) -> list[ModelInfo]:
    out: list[ModelInfo] = []
    if engine == "radiance":
        for m in raw_models:
            if not isinstance(m, dict):
                continue
            out.append(
                ModelInfo(
                    id=str(m.get("id", "?")),
                    status=str(m.get("state") or m.get("status", {}).get("value", "unknown")),
                    engine="radiance",
                    source="virtual" if m.get("virtual") else ("adapter" if m.get("adapter") else "fleet"),
                    sidecars=[],
                    in_flight=int(m.get("in_flight") or 0),
                    waiting=int(m.get("waiting") or 0),
                    max_in_flight=m.get("max_in_flight"),
                    max_num_seqs=m.get("max_num_seqs"),
                    raw=m,
                )
            )
    else:
        for m in raw_models:
            if not isinstance(m, dict):
                continue
            st = m.get("status")
            status_val = st.get("value", "unknown") if isinstance(st, dict) else str(st or "unknown")
            out.append(
                ModelInfo(
                    id=str(m.get("id", "?")),
                    status=status_val,
                    engine="llama",
                    source=str(m.get("source", "-")),
                    sidecars=list(m.get("sidecars") or []),
                    raw=m,
                )
            )
    return out


def resolve_model(models: list[ModelInfo], selector: str) -> ModelInfo:
    for m in models:
        if m.id == selector:
            return m
    if selector.isdigit():
        idx = int(selector)
        if idx < 1 or idx > len(models):
            die(f"model number {idx} out of range (1..{len(models)}). Run `llama-handler models`.")
        return models[idx - 1]
    matches = difflib.get_close_matches(selector, [m.id for m in models], n=3, cutoff=0.45)
    hint = f" Did you mean: {', '.join(matches)}?" if matches else ""
    die(f"model '{selector}' not found.{hint} Run `llama-handler models` to list available models.")


# ---------------------------------------------------------------------------
# Idle / active-request detection (used before auto-switching engines)
# ---------------------------------------------------------------------------


def check_engine_busy(
    host: str,
    port: int,
    engine: str,
    api_key: str | None = None,
) -> BusyReport:
    """Inspect whether `host:port` is actively processing or queueing requests."""
    key = api_key if api_key is not None else get_radiance_api_key()
    if engine == "radiance":
        fleet = try_api(host, port, "GET", "/admin/fleet", timeout=5.0, quiet=True, api_key=key)
        if isinstance(fleet, dict) and isinstance(fleet.get("models"), list):
            total_in_flight = 0
            total_waiting = 0
            details: list[str] = []
            for m in fleet["models"]:
                if not isinstance(m, dict) or m.get("parent"):
                    continue
                inf = int(m.get("in_flight") or 0)
                wait = int(m.get("waiting") or 0)
                state = str(m.get("state") or "")
                total_in_flight += inf
                total_waiting += wait
                if inf > 0 or wait > 0:
                    details.append(f"{m.get('id', '?')}: {inf} in-flight, {wait} waiting")
                elif state == "loading":
                    details.append(f"{m.get('id', '?')}: currently loading")
            busy = total_in_flight > 0 or total_waiting > 0 or bool(details)
            return BusyReport(busy=busy, in_flight=total_in_flight, waiting=total_waiting, details=details)

        # Fallback to /load (always available on single-engine or fleet)
        load = try_api(host, port, "GET", "/load", timeout=5.0, quiet=True, api_key=key)
        if isinstance(load, dict):
            inf = int(load.get("server_load") or 0)
            details = [f"server_load={inf}"] if inf > 0 else []
            return BusyReport(busy=inf > 0, in_flight=inf, waiting=0, details=details)
        return BusyReport(busy=False, in_flight=0, waiting=0)

    # llama.cpp router mode: check /models then /slots?model=<id> for loaded/loading models.
    resp = try_api(host, port, "GET", "/models", timeout=5.0, quiet=True)
    if not isinstance(resp, dict) or not isinstance(resp.get("data"), list):
        return BusyReport(busy=False, in_flight=0, waiting=0)

    total_in_flight = 0
    details = []
    for m in resp["data"]:
        if not isinstance(m, dict):
            continue
        mid = str(m.get("id", ""))
        st = m.get("status")
        val = st.get("value", "") if isinstance(st, dict) else ""
        if val == "loading":
            details.append(f"{mid}: currently loading")
            continue
        if val != "loaded":
            # `sleeping` and `unloaded` models have no active requests.
            continue
        q = urllib.parse.urlencode({"model": mid})
        slots = try_api(host, port, "GET", f"/slots?{q}", timeout=5.0, quiet=True)
        if isinstance(slots, list):
            active = sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing"))
            total_in_flight += active
            if active > 0:
                details.append(f"{mid}: {active} active slot(s)")
    return BusyReport(
        busy=total_in_flight > 0 or bool(details),
        in_flight=total_in_flight,
        waiting=0,
        details=details,
    )


# ---------------------------------------------------------------------------
# Model lifecycle operations (unified across llama.cpp & Radiance)
# ---------------------------------------------------------------------------


def wait_for_status(
    host: str,
    port: int,
    engine: str,
    model_id: str,
    desired: set[str],
    timeout: float = 180.0,
    api_key: str | None = None,
) -> str:
    """Poll until `model_id` reaches a state in `desired`; tolerate transient errors."""
    key = api_key if api_key is not None else get_radiance_api_key()
    deadline = time.monotonic() + timeout
    last = "unknown"
    while time.monotonic() < deadline:
        if engine == "radiance":
            resp = try_api(host, port, "GET", "/admin/fleet", quiet=True, api_key=key)
            raw = resp.get("models", []) if isinstance(resp, dict) else None
        else:
            resp = try_api(host, port, "GET", "/models", quiet=True)
            raw = resp.get("data", []) if isinstance(resp, dict) else None

        if isinstance(raw, list):
            for m in normalize_models(raw, engine):
                if m.id == model_id:
                    last = m.status
                    if last in desired:
                        return last
                    if last == "failed":
                        die(f"model '{model_id}' entered failed state")
                    break
        time.sleep(1.0)
    die(f"timed out waiting for '{model_id}' to become {'/'.join(sorted(desired))} (last: {last})")


def load_model(
    host: str,
    port: int,
    engine: str,
    model_id: str,
    *,
    no_wait: bool = False,
    timeout: float = 180.0,
    api_key: str | None = None,
) -> str | None:
    key = api_key if api_key is not None else get_radiance_api_key()
    if engine == "radiance":
        encoded = urllib.parse.quote(model_id, safe="")
        # Always trigger async (?wait=0) so our own timeout/polling loop controls UX.
        api_request(host, port, "POST", f"/admin/models/{encoded}/load?wait=0", api_key=key)
        if no_wait:
            return None
        return wait_for_status(host, port, engine, model_id, {"resident"}, timeout=timeout, api_key=key)

    api_request(host, port, "POST", "/models/load", {"model": model_id})
    if no_wait:
        return None
    return wait_for_status(host, port, engine, model_id, {"loaded"}, timeout=timeout)


def unload_model(
    host: str,
    port: int,
    engine: str,
    model_id: str,
    *,
    park: bool = False,
    no_wait: bool = False,
    timeout: float = 60.0,
    api_key: str | None = None,
) -> str | None:
    key = api_key if api_key is not None else get_radiance_api_key()
    if engine == "radiance":
        encoded = urllib.parse.quote(model_id, safe="")
        action = "park" if park else "unload"
        desired = {"parked"} if park else {"cold"}
        api_request(
            host, port, "POST", f"/admin/models/{encoded}/{action}", timeout=max(timeout, 60.0), api_key=key
        )
        if no_wait:
            return None
        return wait_for_status(host, port, engine, model_id, desired, timeout=timeout, api_key=key)

    api_request(host, port, "POST", "/models/unload", {"model": model_id})
    if no_wait:
        return None
    return wait_for_status(host, port, engine, model_id, {"unloaded"}, timeout=timeout)


def set_radiance_parallel(
    host: str,
    port: int,
    max_in_flight: int,
    model_id: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Live-update Radiance concurrency cap (`POST /admin/max-in-flight` or per-model)."""
    key = api_key if api_key is not None else get_radiance_api_key()
    if model_id:
        encoded = urllib.parse.quote(model_id, safe="")
        path = f"/admin/models/{encoded}/max-in-flight"
    else:
        path = "/admin/max-in-flight"
    res = api_request(host, port, "POST", path, {"max_in_flight": max_in_flight}, api_key=key)
    return res if isinstance(res, dict) else {}
