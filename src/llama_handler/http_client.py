"""Resilient stdlib HTTP JSON client for llama-server and Radiance APIs."""

from __future__ import annotations

import http.client
import json
import sys
from typing import Any


def api_url(host: str, port: int, path: str) -> str:
    return f"http://{host}:{port}{path}"


def try_api(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
    quiet: bool = False,
    api_key: str | None = None,
) -> Any:
    """Issue an API request; return the parsed JSON body, or None on failure.

    Uses `http.client.HTTPConnection` without forcing `Connection: close` so
    the client closes first on ephemeral ports rather than leaving the server
    port in kernel `TIME_WAIT` right before engine switches. Handles raw
    `OSError` / `HTTPException` and `JSONDecodeError` cleanly.
    """
    url = api_url(host, port, path)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw_body = resp.read().decode("utf-8", errors="replace")
        if resp.status >= 400:
            err_body = raw_body.strip()
            try:
                parsed = json.loads(err_body)
                if isinstance(parsed, dict):
                    err_obj = parsed.get("error")
                    if isinstance(err_obj, dict):
                        msg = err_obj.get("message") or err_body
                    elif isinstance(err_obj, str):
                        msg = err_obj
                    else:
                        msg = err_body
                else:
                    msg = err_body
            except json.JSONDecodeError:
                msg = err_body or resp.reason
            if not quiet:
                print(f"error: HTTP {resp.status} from {method} {path}: {msg}", file=sys.stderr)
            return None
        return json.loads(raw_body) if raw_body else {}
    except (http.client.HTTPException, OSError) as exc:
        if not quiet:
            print(f"error: cannot reach server at {url}: {exc}", file=sys.stderr)
        return None
    except json.JSONDecodeError:
        if not quiet:
            print(f"error: invalid JSON response from {url}", file=sys.stderr)
        return None
    finally:
        if conn is not None:
            conn.close()


def api_request(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
    api_key: str | None = None,
) -> Any:
    result = try_api(
        host,
        port,
        method,
        path,
        payload=payload,
        timeout=timeout,
        quiet=False,
        api_key=api_key,
    )
    if result is None:
        sys.exit(1)
    return result
