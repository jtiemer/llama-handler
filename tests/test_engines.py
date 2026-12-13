"""Tests for resilient HTTP client, engine detection, and idle/busy checks."""

from __future__ import annotations

import json
import socket
import threading
import time

from llama_handler import engines
from llama_handler.http_client import try_api


def _http_ok(payload: object) -> bytes:
    body = json.dumps(payload).encode()
    return (
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
    )


def _rst_server(reset_duration: float, responder):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)
    port = srv.getsockname()[1]
    t0 = time.monotonic()

    def run():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            if time.monotonic() - t0 < reset_duration:
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
                conn.close()
                continue
            try:
                if conn.recv(65536):
                    conn.sendall(responder())
            except OSError:
                pass
            finally:
                conn.close()

    threading.Thread(target=run, daemon=True).start()
    return port, srv


def test_try_api_survives_connection_reset_and_non_json():
    port, srv = _rst_server(999, None)
    try:
        assert try_api("127.0.0.1", port, "GET", "/health", timeout=3.0, quiet=True) is None
    finally:
        srv.close()

    # Non-JSON 200 response -> returns None cleanly (no JSONDecodeError traceback)
    port2, srv2 = _rst_server(
        0.0,
        lambda: b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n<html>ok!",
    )
    try:
        assert try_api("127.0.0.1", port2, "GET", "/health", timeout=3.0, quiet=True) is None
    finally:
        srv2.close()


def test_wait_for_server_recovers_after_reset_window():
    port, srv = _rst_server(0.4, lambda: _http_ok({"status": "ok"}))
    try:
        assert engines.wait_for_server("127.0.0.1", port, timeout=5.0) is True
    finally:
        srv.close()


def test_check_engine_busy_radiance(monkeypatch):
    def fake_try_api(host, port, method, path, **kwargs):
        if path == "/admin/fleet":
            return {
                "models": [
                    {"id": "qwen4", "state": "resident", "in_flight": 2, "waiting": 1},
                    {"id": "qwen4:lora1", "parent": "qwen4", "in_flight": 1, "waiting": 0},
                ]
            }
        return None

    monkeypatch.setattr(engines, "try_api", fake_try_api)
    rep = engines.check_engine_busy("127.0.0.1", 8080, "radiance")
    assert rep.busy is True
    assert rep.in_flight == 2
    assert rep.waiting == 1


def test_check_engine_busy_llama_sleeping_vs_active(monkeypatch):
    def fake_idle(host, port, method, path, **kwargs):
        if path == "/models":
            return {"data": [{"id": "m1", "status": {"value": "sleeping"}}]}
        raise AssertionError(f"should not query slots for sleeping model: {path}")

    monkeypatch.setattr(engines, "try_api", fake_idle)
    assert engines.check_engine_busy("127.0.0.1", 8080, "llama").busy is False

    def fake_active(host, port, method, path, **kwargs):
        if path == "/models":
            return {"data": [{"id": "m1", "status": {"value": "loaded"}}]}
        if path.startswith("/slots?"):
            return [{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False}]
        return None

    monkeypatch.setattr(engines, "try_api", fake_active)
    rep = engines.check_engine_busy("127.0.0.1", 8080, "llama")
    assert rep.busy is True
    assert rep.in_flight == 1


def test_detect_live_engine_distinguishes_radiance_and_llama(monkeypatch):
    monkeypatch.setattr(
        engines,
        "try_api",
        lambda host, port, method, path, **kw: {"models": []} if path == "/admin/fleet" else None,
    )
    assert engines.detect_live_engine("127.0.0.1", 8080) == "radiance"

    monkeypatch.setattr(
        engines,
        "try_api",
        lambda host, port, method, path, **kw: (
            {"data": [{"id": "a", "owned_by": "llamacpp"}]} if path == "/models" else None
        ),
    )
    assert engines.detect_live_engine("127.0.0.1", 8080) == "llama"


def test_http_client_auth_header_and_error_message():
    seen_req: list[bytes] = []
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    def run():
        for status, body in (
            (b"200 OK", b'{"ok":true}'),
            (b"400 Bad Request", b'{"error":{"message":"invalid model"}}'),
        ):
            conn, _ = srv.accept()
            try:
                seen_req.append(conn.recv(4096))
                conn.sendall(
                    b"HTTP/1.1 "
                    + status
                    + b"\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(body)).encode()
                    + b"\r\n\r\n"
                    + body
                )
            finally:
                conn.close()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    try:
        res = try_api("127.0.0.1", port, "GET", "/v1/models", api_key="tok123", timeout=3.0, quiet=True)
        assert res == {"ok": True}
        err = try_api(
            "127.0.0.1", port, "POST", "/models/load", payload={"model": "x"}, timeout=3.0, quiet=True
        )
        assert err is None
    finally:
        t.join(timeout=3.0)
        srv.close()

    assert b"Authorization: Bearer tok123" in seen_req[0]
    assert b"Connection: close" not in seen_req[0]


def test_resolve_model_exact_id_precedes_numeric_index():
    import pytest

    models = [
        engines.ModelInfo(id="alpha", status="loaded", engine="llama"),
        engines.ModelInfo(id="2", status="unloaded", engine="llama"),
        engines.ModelInfo(id="gamma", status="unloaded", engine="llama"),
    ]
    # Exact ID "2" wins over 1-based index 2 (which happens to be "2" here; test index 1 vs exact "1")
    models_tricky = [
        engines.ModelInfo(id="first", status="loaded", engine="llama"),
        engines.ModelInfo(id="1", status="unloaded", engine="llama"),
    ]
    assert engines.resolve_model(models_tricky, "1").id == "1"
    assert engines.resolve_model(models, "1").id == "alpha"
    assert engines.resolve_model(models, "gamma").id == "gamma"

    with pytest.raises(SystemExit):
        engines.resolve_model(models, "99")
    with pytest.raises(SystemExit):
        engines.resolve_model(models, "missing")


def test_load_unload_and_wait_for_status(monkeypatch):
    import pytest

    calls: list[tuple[str, str, object]] = []
    poll_states = iter(
        [None, [{"id": "org/m:1", "state": "loading"}], [{"id": "org/m:1", "state": "resident"}]]
    )

    def fake_api_req(host, port, method, path, payload=None, **kw):
        calls.append((method, path, payload))
        return {}

    def fake_try_api(host, port, method, path, **kw):
        nxt = next(poll_states, [{"id": "org/m:1", "state": "parked"}])
        return {"models": nxt} if nxt is not None else None

    monkeypatch.setattr(engines, "api_request", fake_api_req)
    monkeypatch.setattr(engines, "try_api", fake_try_api)
    monkeypatch.setattr(engines.time, "sleep", lambda _: None)

    final = engines.load_model("127.0.0.1", 8080, "radiance", "org/m:1", timeout=5.0)
    assert final == "resident"
    assert calls[0] == ("POST", "/admin/models/org%2Fm%3A1/load?wait=0", None)

    parked = engines.unload_model("127.0.0.1", 8080, "radiance", "org/m:1", park=True, timeout=5.0)
    assert parked == "parked"
    assert calls[1] == ("POST", "/admin/models/org%2Fm%3A1/park", None)

    # Failed state aborts immediately
    monkeypatch.setattr(engines, "try_api", lambda *a, **kw: {"models": [{"id": "m", "state": "failed"}]})
    with pytest.raises(SystemExit):
        engines.wait_for_status("127.0.0.1", 8080, "radiance", "m", {"resident"}, timeout=5.0)


def test_engine_webui_url_isolates_loopback_origins():
    assert engines.engine_webui_url("127.0.0.1", 8080, "llama") == "http://127.0.0.1:8080/"
    assert engines.engine_webui_url("127.0.0.1", 8080, "radiance") == "http://localhost:8080/"
    assert engines.engine_webui_url("localhost", 8080, "llama") == "http://127.0.0.1:8080/"
    assert engines.engine_webui_url("localhost", 9090, "radiance") == "http://localhost:9090/"
    assert engines.engine_webui_url("192.168.1.50", 8080, "radiance") == "http://192.168.1.50:8080/"
