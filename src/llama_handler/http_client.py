"""Resilient stdlib HTTP JSON client for llama-server and Radiance APIs."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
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

    Handles raw OSError (ConnectionResetError during container startup, read
    timeouts) and JSONDecodeError cleanly without raising tracebacks.
    """
    url = api_url(host, port, path)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)  # noqa: S310 - http:// via api_url()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - http:// via api_url()
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace").strip()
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
            msg = err_body or str(exc.reason)
        if not quiet:
            print(f"error: HTTP {exc.code} from {method} {path}: {msg}", file=sys.stderr)
        return None
    except urllib.error.URLError as exc:
        if not quiet:
            print(f"error: cannot reach server at {url}: {exc.reason}", file=sys.stderr)
        return None
    except OSError as exc:
        if not quiet:
            print(f"error: cannot reach server at {url}: {exc}", file=sys.stderr)
        return None
    except json.JSONDecodeError:
        if not quiet:
            print(f"error: invalid JSON response from {url}", file=sys.stderr)
        return None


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
