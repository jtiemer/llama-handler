"""CLI handler for `metrics`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llama_handler.cli.helpers import _maybe_load_config
from llama_handler.common import resolve_target
from llama_handler.metrics import collect_metrics


def cmd_metrics(args: argparse.Namespace) -> None:
    """Aggregate llama.cpp and Radiance container logs into Parquet performance metrics."""
    targets = [resolve_target(args.target)] if args.target else None
    cfg = _maybe_load_config(args, required=False)
    hf_cache = Path(args.hf_cache).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    result = collect_metrics(
        targets=targets,
        metrics_dir=out_dir,
        full=args.full,
        master_config=cfg,
        hf_cache=hf_cache,
        hardware_override=getattr(args, "hardware_profile", None),
    )

    if args.json:
        print(
            json.dumps(
                {
                    "output_path": str(result.output_path) if result.output_path else None,
                    "mode": "full" if result.full else "incremental",
                    "collected_at_utc": result.collected_at_utc.isoformat(),
                    "total_rows": result.total_rows,
                    "request_rows": result.request_rows,
                    "error_rows": result.error_rows,
                    "per_target_counts": result.per_target_counts,
                    "config_files": [str(p) for p in result.config_files],
                },
                indent=2,
            )
        )
        return

    if result.output_path is None:
        scope = ", ".join(result.per_target_counts.keys()) or "none"
        print(f"No new completed requests or errors found (checked targets: {scope}).")
        return

    mode_label = "full dump" if result.full else "incremental"
    print(
        f"Wrote {result.total_rows} rows ({result.request_rows} requests, "
        f"{result.error_rows} errors) [{mode_label}]:"
    )
    print(f"  Parquet: {result.output_path}")
    for t, count in result.per_target_counts.items():
        if count:
            print(f"  {t:<13}: {count} rows")
    for cfg_path in result.config_files:
        print(f"  Config:  {cfg_path}")
