"""Env-gated pytest entry for the pi-agent benchmark harness.

Skipped in normal test runs. Enable with:

- ``LLAMA_HANDLER_BENCH=1``    -> ``test_benchmark_harness_smoke`` only
  (stub pi, shallow clone, minimal turns, no venv, no metrics: exercises
  setup, the RPC driver, state probes, and summary writing — fast, no model).
- ``LLAMA_HANDLER_BENCH=live`` -> also ``test_benchmark_live``: a full real
  benchmark run (real pi, full clone, real turns, windowed metrics). Long —
  hours — and requires ``pi`` on PATH (or ``PI_BIN``) plus a running engine.

Run directly instead of pytest:
``uv run python tests/benchmark/run_benchmark.py [flags]``
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from benchmark import run_benchmark  # noqa: E402

BENCH_ENV = os.environ.get("LLAMA_HANDLER_BENCH", "")

pytestmark = pytest.mark.skipif(
    not BENCH_ENV,
    reason="benchmark suite: set LLAMA_HANDLER_BENCH=1 (stub smoke) or =live (full run)",
)


def test_benchmark_harness_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub-pi plumbing run of both tests: setup, RPC loop, probes, summary."""
    # Defer the stub's summary so the verify/finalize phases are exercised too.
    monkeypatch.setenv("BENCH_STUB_DEFER_SUMMARY", "1")
    args = [
        "--stub-pi",
        "--skip-venv",
        "--skip-metrics",
        "--shallow",
        "1",
        "--max-turns",
        "5",
        "--workspace-root",
        str(tmp_path / "ws"),
        "--metrics-dir",
        str(tmp_path / "metrics"),
        "--clean",
    ]
    rc = run_benchmark.main(args)
    assert rc == 0, "stub smoke run reported failure (see output above)"
    summary_copies = list((tmp_path / "metrics" / "benchmark").glob("run-summary-*.json"))
    assert summary_copies, "run summary was not kept alongside metrics"


def test_benchmark_live() -> None:
    """Full real benchmark run (both tests, all config sets). Opt-in: =live."""
    if BENCH_ENV != "live":
        pytest.skip("full benchmark run: set LLAMA_HANDLER_BENCH=live")
    if not os.environ.get("PI_BIN") and shutil.which("pi") is None:
        pytest.skip("pi binary not on PATH (install pi or set PI_BIN)")
    rc = run_benchmark.main([])
    assert rc == 0, "live benchmark run reported failure (see run-summary.json)"
