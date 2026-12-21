"""TTY-aware ANSI styling helpers honoring `NO_COLOR` and `FORCE_COLOR`."""

from __future__ import annotations

import os
import sys
from typing import TextIO


def use_color(stream: TextIO | None = None) -> bool:
    """Return True when ANSI colors should be emitted to `stream`."""
    if os.environ.get("NO_COLOR") is not None:
        return False
    force = os.environ.get("FORCE_COLOR", "").strip().lower()
    if force in {"1", "true", "yes"}:
        return True
    if os.environ.get("TERM", "").strip().lower() == "dumb":
        return False
    target = stream if stream is not None else sys.stdout
    try:
        return bool(target.isatty())
    except OSError:
        return False


def _wrap(text: str, code: str, *, stream: TextIO | None = None) -> str:
    if not use_color(stream):
        return text
    return f"\033[{code}m{text}\033[0m"


def bold(text: str, *, stream: TextIO | None = None) -> str:
    return _wrap(text, "1", stream=stream)


def dim(text: str, *, stream: TextIO | None = None) -> str:
    return _wrap(text, "2", stream=stream)


def green(text: str, *, stream: TextIO | None = None) -> str:
    return _wrap(text, "32", stream=stream)


def yellow(text: str, *, stream: TextIO | None = None) -> str:
    return _wrap(text, "33", stream=stream)


def red(text: str, *, stream: TextIO | None = None) -> str:
    return _wrap(text, "31", stream=stream)


def cyan(text: str, *, stream: TextIO | None = None) -> str:
    return _wrap(text, "36", stream=stream)


def status_badge(state: str, *, stream: TextIO | None = None) -> str:
    """Colorize a container/model state token on interactive terminals."""
    low = state.lower()
    if low in {"running", "loaded", "resident", "idle", "reachable"}:
        return green(state, stream=stream)
    if low in {"sleeping", "parked", "loading", "waiting", "created", "busy"}:
        return yellow(state, stream=stream)
    if low in {"exited", "stopped", "failed", "unreachable", "dead"}:
        return red(state, stream=stream)
    return dim(state, stream=stream)
