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
