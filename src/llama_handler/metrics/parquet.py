"""PyArrow schema, incremental watermark scanning, and Parquet output."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llama_handler.common import die
from llama_handler.metrics.records import SCHEMA_VERSION, MetricRecord


def _require_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        die(
            "pyarrow is required for `llama-handler metrics`.\n"
            "Install it via uv:\n"
            "  uv pip install 'llama-handler[metrics]'   # or: uv sync --extra metrics\n"
            "Or on Arch Linux:\n"
            "  sudo pacman -S python-pyarrow"
        )
    return pa, pq


def build_arrow_schema(pa: Any) -> Any:
    """Explicit Arrow schema so every Parquet file has identical column order & types."""
    ts_utc = pa.timestamp("us", tz="UTC")
    return pa.schema(
        [
            ("record_type", pa.string()),
            ("request_id", pa.string()),
            ("collected_at_utc", ts_utc),
            ("started_at_utc", ts_utc),
            ("stopped_at_utc", ts_utc),
            ("engine_ts_start_raw", pa.string()),
            ("engine_ts_stop_raw", pa.string()),
            ("engine_uptime_start_s", pa.float64()),
            ("engine_uptime_stop_s", pa.float64()),
            ("engine", pa.string()),
            ("backend", pa.string()),
            ("target", pa.string()),
            ("engine_version", pa.string()),
            ("engine_revision", pa.string()),
            ("image", pa.string()),
            ("image_id", pa.string()),
            ("image_digest", pa.string()),
            ("container_name", pa.string()),
            ("container_id", pa.string()),
            ("runtime", pa.string()),
            ("config_hash", pa.string()),
            ("model", pa.string()),
            ("model_uri", pa.string()),
            ("model_repo", pa.string()),
            ("model_revision", pa.string()),
            ("model_file", pa.string()),
            ("model_format", pa.string()),
            ("model_quant", pa.string()),
            ("model_blob_sha256", pa.string()),
            ("slot_id", pa.int64()),
            ("configured_parallel", pa.int64()),
            ("parallel_active", pa.bool_()),
            ("concurrent_requests_max", pa.int64()),
            ("overlapping_request_ids", pa.string()),
            ("request_kind", pa.string()),
            ("finish_reason", pa.string()),
            ("truncated", pa.bool_()),
            ("num_messages", pa.int64()),
            ("num_tools", pa.int64()),
            ("max_tokens_requested", pa.int64()),
            ("error_type", pa.string()),
            ("error_message", pa.string()),
            ("prompt_tokens", pa.int64()),
            ("prompt_tokens_cached", pa.int64()),
            ("prompt_cache_hit_ratio", pa.float64()),
            ("prompt_eval_ms", pa.float64()),
            ("prompt_ms_per_token", pa.float64()),
            ("prompt_tps", pa.float64()),
            ("eval_tokens", pa.int64()),
            ("reasoning_tokens", pa.int64()),
            ("reasoning_ratio", pa.float64()),
            ("eval_ms", pa.float64()),
            ("eval_ms_per_token", pa.float64()),
            ("eval_tps", pa.float64()),
            ("tg_3s_min", pa.float64()),
            ("tg_3s_max", pa.float64()),
            ("tg_3s_samples", pa.int64()),
            ("total_tokens", pa.int64()),
            ("total_ms", pa.float64()),
            ("wall_ms", pa.float64()),
            ("overhead_ms", pa.float64()),
            ("ttft_ms", pa.float64()),
            ("context_tokens_end", pa.int64()),
            ("n_ctx_slot", pa.int64()),
            ("context_utilization", pa.float64()),
            ("slot_select_reason", pa.string()),
            ("slot_lcp_similarity", pa.float64()),
            ("kv_cache_keep_ratio", pa.float64()),
            ("cold_start", pa.bool_()),
            ("model_load_ms", pa.float64()),
            ("draft_mechanism", pa.string()),
            ("draft_n_max", pa.int64()),
            ("draft_tokens_generated", pa.int64()),
            ("draft_tokens_accepted", pa.int64()),
            ("draft_acceptance_rate", pa.float64()),
            ("draft_mean_accepted_len", pa.float64()),
            ("graphs_reused", pa.int64()),
            ("graph_reallocs_same", pa.int64()),
            ("graph_reallocs_changed", pa.int64()),
            ("kv_cache_dtype", pa.string()),
            ("batch_size", pa.int64()),
            ("ubatch_size", pa.int64()),
            ("hardware_profile", pa.string()),
            ("gpu_name", pa.string()),
            ("gfx_target", pa.string()),
            ("vram_mib", pa.int64()),
            ("host_ram_mib", pa.int64()),
            ("unified_memory", pa.bool_()),
            ("cpu_model", pa.string()),
            ("cpu_cores", pa.int64()),
            ("cpu_threads", pa.int64()),
            ("cpu_governor", pa.string()),
            ("cpu_epp", pa.string()),
        ]
    )


def is_full_dump_file(path: Path) -> bool:
    """Return True if a Parquet filename represents a `--full` dump (excluded from incremental watermarks)."""
    return "_full_" in path.stem


def scan_existing_watermarks(metrics_dir: Path) -> tuple[dict[str, datetime], set[tuple[str, str]]]:
    """Scan existing incremental Parquet files to find per-container high-water marks.

    Explicitly ignores `--full` dump files (`*_full_*.parquet`) so full dumps
    never bias incremental pickup timestamps.
    """
    watermarks: dict[str, datetime] = {}
    seen_keys: set[tuple[str, str]] = set()
    if not metrics_dir.is_dir():
        return watermarks, seen_keys

    parquet_files = sorted(
        p for p in metrics_dir.glob("*.parquet") if p.is_file() and not is_full_dump_file(p)
    )
    if not parquet_files:
        return watermarks, seen_keys

    _, pq = _require_pyarrow()
    cols = ["container_id", "stopped_at_utc", "request_id"]
    for pf in parquet_files:
        try:
            table = pq.read_table(pf, columns=cols)
        except Exception as exc:  # noqa: BLE001 - tolerate corrupt/unrelated parquet files
            print(f"Warning: skipping unreadable parquet file {pf.name}: {exc}", file=sys.stderr)
            continue

        cids = table.column("container_id").to_pylist()
        stops = table.column("stopped_at_utc").to_pylist()
        rids = table.column("request_id").to_pylist()
        for cid, stop_dt, rid in zip(cids, stops, rids, strict=False):
            if not cid:
                continue
            cid_s = str(cid)
            if rid:
                seen_keys.add((cid_s, str(rid)))
            if isinstance(stop_dt, datetime):
                stop_utc = (
                    stop_dt.replace(tzinfo=timezone.utc)
                    if stop_dt.tzinfo is None
                    else stop_dt.astimezone(timezone.utc)
                )
                prev = watermarks.get(cid_s)
                if prev is None or stop_utc > prev:
                    watermarks[cid_s] = stop_utc

    return watermarks, seen_keys


def filter_incremental_records(
    records: list[MetricRecord],
    *,
    collected_at_utc: datetime,
    watermarks: dict[str, datetime],
    seen_keys: set[tuple[str, str]],
    full: bool = False,
) -> list[MetricRecord]:
    """Filter parsed records up to `collected_at_utc`, picking up after existing watermarks unless `full=True`."""
    kept: list[MetricRecord] = []
    for rec in records:
        ts = rec.stopped_at_utc
        if ts is None or ts > collected_at_utc:
            continue
        if not full:
            key = (rec.container_id, rec.request_id)
            if key in seen_keys:
                continue
            wm = watermarks.get(rec.container_id)
            if wm is not None and ts < wm:
                continue
        kept.append(rec)
    return kept


def make_output_filename(collected_at_utc: datetime, *, full: bool = False) -> str:
    stamp = collected_at_utc.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if full:
        return f"inference_metrics_full_{stamp}.parquet"
    return f"inference_metrics_{stamp}.parquet"


def write_metrics_parquet(
    records: list[MetricRecord],
    *,
    output_path: Path,
    config_snapshots: dict[str, dict[str, Any]],
) -> Path:
    """Write consolidated MetricRecords to a strongly typed Parquet file with embedded config metadata."""
    pa, pq = _require_pyarrow()
    schema = build_arrow_schema(pa)
    metadata = {
        b"llama_handler.schema_version": SCHEMA_VERSION.encode("utf-8"),
        b"llama_handler.config_snapshot": json.dumps(
            config_snapshots, sort_keys=True, ensure_ascii=True
        ).encode("utf-8"),
    }
    schema_with_meta = schema.with_metadata(metadata)

    rows = [r.to_dict() for r in records]
    columns: dict[str, list[Any]] = {field.name: [row.get(field.name) for row in rows] for field in schema}
    table = pa.table(columns, schema=schema_with_meta)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path, compression="zstd")
    return output_path
