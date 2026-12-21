"""Lightweight CLI entrypoint with ultra-fast `_complete` dispatch."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "_complete":
        from llama_handler.completion import run_fast_complete

        raise SystemExit(run_fast_complete(raw_argv[1:]))

    from llama_handler.cli.main import main as cli_main

    cli_main(raw_argv)
