"""Windowed metrics collection for benchmark runs.

Reuses the `llama_handler.metrics` pipeline (imports only; `src/` is never
modified): fetch the live engine container's logs, parse them into
`MetricRecord`s, then keep only records whose effective timestamp
(`stopped_at_utc`, falling back to `started_at_utc`) falls inside
`[start_utc, end_utc]` — the benchmark test's wall-clock window.

Output: `<metrics_dir>/benchmark/inference_metrics_<tag>_<stamp>.parquet`,
same schema + embedded config snapshot as `llama-handler metrics`. The file
is always written, even when the window contains zero records. The
`benchmark/` subdirectory sits outside the default incremental watermark
scan (which globs `<metrics_dir>/*.parquet` non-recursively), so benchmark
and default collection streams stay independent; the `_benchmark-` tag in
the filename marks provenance.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from llama_handler.common import DEFAULT_METRICS_DIR
from llama_handler.config import MasterConfig
from llama_handler.container import container_info, get_runtime
from llama_handler.hardware import detect_cpu_info, detect_hardware
from llama_handler.metrics import (
    build_config_snapshot,
    compute_request_overlaps,
    extract_container_meta,
    fetch_container_logs,
    parse_llama_logs,
    parse_radiance_logs,
    save_config_snapshot,
    write_metrics_parquet,
)


def _as_utc(dt: datetime) -> datetime:
    """Normalize a datetime to aware UTC (naive values are assumed UTC)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _read_text_if_exists(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def collect_window_metrics(
    *,
    target: str,
    start_utc: datetime,
    end_utc: datetime,
    tag: str,
    metrics_dir: Path | None = None,
    master_config: MasterConfig | None = None,
    hf_cache: Path | None = None,
    hardware_override: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[Path, int, int, int, Path | None]:
    """Collect engine metrics for one time window into a tagged benchmark Parquet file.

    Returns `(output_path, total_rows, request_rows, error_rows, config_file)`.
    Raises `SystemExit` when the target container does not exist or pyarrow is
    missing (both mirror `llama-handler metrics` failure behavior).
    """
    collected_at = _as_utc(now_utc or datetime.now(timezone.utc))
    start_utc, end_utc = _as_utc(start_utc), _as_utc(end_utc)
    if start_utc > end_utc:
        raise ValueError(
            f"invalid metrics window: start_utc ({start_utc.isoformat()}) > end_utc ({end_utc.isoformat()})"
        )

    # Ensures pyarrow is present before any container I/O (die()s with a clear hint).
    from llama_handler.metrics import _require_pyarrow

    _require_pyarrow()
    out_dir = Path(metrics_dir or DEFAULT_METRICS_DIR).expanduser().resolve() / "benchmark"
    rt = get_runtime()

    from llama_handler.common import TARGETS

    if target not in TARGETS:
        raise SystemExit(f"error: unknown benchmark target '{target}'")
    tcfg = TARGETS[target]
    info = container_info(tcfg["container"])
    if info is None:
        raise SystemExit(f"error: container '{tcfg['container']}' does not exist; start the engine first")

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
    meta = extract_container_meta(target, info, runtime=rt)
    log_lines = fetch_container_logs(meta.container_name, runtime=rt)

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

    # Overlap stats must be computed on the full parsed history before slicing.
    compute_request_overlaps(parsed)

    kept = [r for r in parsed if _in_window(r, start_utc, end_utc)]

    cfg_hash, snapshot = build_config_snapshot(
        meta=meta,
        hardware=hw,
        cpu=cpu,
        master_config=master_config,
        rendered_config_text=rendered_text,
        worker_args=worker_args or None,
    )
    cfg_file = save_config_snapshot(out_dir, cfg_hash, snapshot)
    for rec in kept:
        rec.config_hash = cfg_hash

    min_utc = datetime.min.replace(tzinfo=timezone.utc)
    kept.sort(
        key=lambda r: (
            _as_utc(r.stopped_at_utc or r.started_at_utc)
            if (r.stopped_at_utc or r.started_at_utc) is not None
            else min_utc,
            r.target,
            r.request_id,
        )
    )
    stamp = collected_at.strftime("%Y%m%dT%H%M%SZ")
    output_path = out_dir / f"inference_metrics_{tag}_{stamp}.parquet"
    write_metrics_parquet(kept, output_path=output_path, config_snapshots={cfg_hash: snapshot})

    req_count = sum(1 for r in kept if r.record_type == "request")
    err_count = sum(1 for r in kept if r.record_type == "error")
    return output_path, len(kept), req_count, err_count, cfg_file


def _in_window(rec: Any, start_utc: datetime, end_utc: datetime) -> bool:
    """True when the record's effective timestamp falls inside the window.

    `stopped_at_utc` when present (completed request), else `started_at_utc`
    (in-flight/error rows). Records with neither timestamp cannot be placed
    and are excluded.
    """
    ts = rec.stopped_at_utc or rec.started_at_utc
    if ts is None:
        return False
    ts = _as_utc(ts)
    return start_utc <= ts <= end_utc
