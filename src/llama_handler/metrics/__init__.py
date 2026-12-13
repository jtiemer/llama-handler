"""Log parsing, exact model identification, config snapshotting, and Parquet export for inference metrics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from llama_handler.common import DEFAULT_METRICS_DIR, TARGETS, die
from llama_handler.config import MasterConfig
from llama_handler.container import container_info, get_runtime
from llama_handler.hardware import detect_cpu_info, detect_hardware
from llama_handler.metrics.containers import (
    ContainerMeta,
    extract_container_meta,
    fetch_container_logs,
    inspect_image_metadata,
)
from llama_handler.metrics.identity import ModelIdentity, resolve_model_identity
from llama_handler.metrics.llama_logs import parse_llama_logs
from llama_handler.metrics.parquet import (
    _require_pyarrow,
    build_arrow_schema,
    filter_incremental_records,
    is_full_dump_file,
    make_output_filename,
    scan_existing_watermarks,
    write_metrics_parquet,
)
from llama_handler.metrics.radiance_logs import parse_radiance_logs
from llama_handler.metrics.records import (
    SCHEMA_VERSION,
    MetricRecord,
    compute_request_overlaps,
    parse_llama_uptime_s,
    parse_rfc3339_utc,
    split_timestamped_line,
)
from llama_handler.metrics.redact import (
    build_config_snapshot,
    redact_command,
    save_config_snapshot,
)


@dataclass
class CollectionResult:
    """Summary of a `llama-handler metrics` invocation."""

    output_path: Path | None
    total_rows: int
    request_rows: int
    error_rows: int
    per_target_counts: dict[str, int]
    config_files: list[Path]
    collected_at_utc: datetime
    full: bool


def _read_text_if_exists(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def collect_metrics(
    *,
    targets: list[str] | None = None,
    metrics_dir: Path | None = None,
    full: bool = False,
    master_config: MasterConfig | None = None,
    hf_cache: Path | None = None,
    hardware_override: str | None = None,
    now_utc: datetime | None = None,
) -> CollectionResult:
    """Collect metrics across selected (or all existing) managed containers into one Parquet file."""
    # Ensure pyarrow is installed up front before doing container I/O.
    _require_pyarrow()

    collected_at = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    out_dir = (metrics_dir or Path(DEFAULT_METRICS_DIR)).expanduser().resolve()
    rt = get_runtime()

    if master_config is not None:
        hw = master_config.hardware
        eff_hf_cache = hf_cache or master_config.hf_cache
        presets_path = master_config.presets_path
        radiance_cfg_path = master_config.radiance_config_path
    else:
        hw = detect_hardware(hardware_override)
        eff_hf_cache = hf_cache
        presets_path = (eff_hf_cache / "presets.ini") if eff_hf_cache is not None else None
        radiance_cfg_path = None

    cpu = detect_cpu_info()

    target_list = targets if targets else list(TARGETS.keys())
    watermarks, seen_keys = ({}, set()) if full else scan_existing_watermarks(out_dir)

    all_kept: list[MetricRecord] = []
    per_target_counts: dict[str, int] = {}
    config_snapshots: dict[str, dict[str, Any]] = {}
    saved_config_files: list[Path] = []

    for target in target_list:
        tcfg = TARGETS[target]
        info = container_info(tcfg["container"])
        if info is None:
            if targets:
                die(f"container '{tcfg['container']}' does not exist")
            continue

        meta = extract_container_meta(target, info, runtime=rt, image_inspect_fn=inspect_image_metadata)
        log_lines = fetch_container_logs(meta.container_name, runtime=rt)

        rendered_text: str | None = None
        worker_args: dict[str, list[str]] = {}
        if meta.engine == "radiance":
            rendered_text = _read_text_if_exists(radiance_cfg_path)
            rad_doc: dict[str, Any] | None = None
            if rendered_text:
                try:
                    loaded = yaml.safe_load(rendered_text)
                    if isinstance(loaded, dict):
                        rad_doc = loaded
                except yaml.YAMLError:
                    rad_doc = None
            parsed = parse_radiance_logs(
                log_lines,
                meta=meta,
                collected_at_utc=collected_at,
                hardware=hw,
                cpu=cpu,
                hf_cache=eff_hf_cache,
                radiance_doc=rad_doc,
                master_config=master_config,
            )
        else:
            rendered_text = _read_text_if_exists(presets_path)
            parsed, worker_args = parse_llama_logs(
                log_lines,
                meta=meta,
                collected_at_utc=collected_at,
                hardware=hw,
                cpu=cpu,
                hf_cache=eff_hf_cache,
            )

        # Compute exact overlapping-request stats on the full parsed history BEFORE incremental slicing.
        compute_request_overlaps(parsed)

        kept = filter_incremental_records(
            parsed,
            collected_at_utc=collected_at,
            watermarks=watermarks,
            seen_keys=seen_keys,
            full=full,
        )
        per_target_counts[target] = len(kept)
        if not kept:
            continue

        cfg_hash, snapshot = build_config_snapshot(
            meta=meta,
            hardware=hw,
            cpu=cpu,
            master_config=master_config,
            rendered_config_text=rendered_text,
            worker_args=worker_args or None,
        )
        cfg_file = save_config_snapshot(out_dir, cfg_hash, snapshot)
        if cfg_file not in saved_config_files:
            saved_config_files.append(cfg_file)
        config_snapshots[cfg_hash] = snapshot

        for rec in kept:
            rec.config_hash = cfg_hash
        all_kept.extend(kept)

    if not all_kept:
        return CollectionResult(
            output_path=None,
            total_rows=0,
            request_rows=0,
            error_rows=0,
            per_target_counts=per_target_counts,
            config_files=saved_config_files,
            collected_at_utc=collected_at,
            full=full,
        )

    # Sort consolidated rows chronologically by stopped_at_utc.
    all_kept.sort(
        key=lambda r: (
            r.stopped_at_utc or datetime.min.replace(tzinfo=timezone.utc),
            r.target,
            r.request_id,
        )
    )
    output_path = out_dir / make_output_filename(collected_at, full=full)
    write_metrics_parquet(all_kept, output_path=output_path, config_snapshots=config_snapshots)

    req_count = sum(1 for r in all_kept if r.record_type == "request")
    err_count = sum(1 for r in all_kept if r.record_type == "error")
    return CollectionResult(
        output_path=output_path,
        total_rows=len(all_kept),
        request_rows=req_count,
        error_rows=err_count,
        per_target_counts=per_target_counts,
        config_files=saved_config_files,
        collected_at_utc=collected_at,
        full=full,
    )


__all__ = [
    "SCHEMA_VERSION",
    "CollectionResult",
    "ContainerMeta",
    "MetricRecord",
    "ModelIdentity",
    "build_arrow_schema",
    "build_config_snapshot",
    "collect_metrics",
    "compute_request_overlaps",
    "extract_container_meta",
    "fetch_container_logs",
    "filter_incremental_records",
    "inspect_image_metadata",
    "is_full_dump_file",
    "make_output_filename",
    "parse_llama_logs",
    "parse_llama_uptime_s",
    "parse_radiance_logs",
    "parse_rfc3339_utc",
    "redact_command",
    "resolve_model_identity",
    "save_config_snapshot",
    "scan_existing_watermarks",
    "split_timestamped_line",
    "write_metrics_parquet",
]
