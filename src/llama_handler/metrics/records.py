"""Unified MetricRecord dataclass, timestamp helpers, and request overlap analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

SCHEMA_VERSION = "1"

# ---------------------------------------------------------------------------
# Timestamp & log-line helpers
# ---------------------------------------------------------------------------

_RFC3339_RE = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})T(?P<time>\d{2}:\d{2}:\d{2})"
    r"(?:\.(?P<frac>\d+))?(?P<tz>Z|[+-]\d{2}:\d{2})"
)
_LLAMA_UPTIME_RE = re.compile(r"^(?P<m>\d+)\.(?P<s>\d{2})\.(?P<ms>\d{3})\.(?P<us>\d{3})$")


def parse_rfc3339_utc(raw: str) -> datetime | None:
    """Parse an RFC3339 timestamp (with optional nanoseconds and offset/Z) into UTC datetime."""
    m = _RFC3339_RE.fullmatch(raw.strip())
    if not m:
        return None
    frac = (m.group("frac") or "")[:6].ljust(6, "0")
    tz = "+00:00" if m.group("tz") == "Z" else m.group("tz")
    iso = f"{m.group('date')}T{m.group('time')}.{frac}{tz}"
    try:
        return datetime.fromisoformat(iso).astimezone(timezone.utc)
    except ValueError:
        return None


def split_timestamped_line(line: str) -> tuple[datetime | None, str]:
    """Split `<rfc3339> <message>`, tolerating torn/interleaved stdout+stderr lines."""
    stripped = line.rstrip("\r\n")
    if not stripped:
        return None, ""
    head, _, rest = stripped.partition(" ")
    ts = parse_rfc3339_utc(head)
    if ts is not None:
        return ts, rest

    # Salvage torn/interleaved lines (e.g. `202026-12-13T13:53:26.310069000+01:00 ...`)
    m = _RFC3339_RE.search(stripped[:48])
    if m:
        ts = parse_rfc3339_utc(m.group(0))
        if ts is not None:
            after = stripped[m.end() :].lstrip(" ")
            return ts, after
    return None, stripped


def parse_llama_uptime_s(raw: str | None) -> float | None:
    """Decode llama.cpp's base-60 `MMMM.SS.mmm.uuu` uptime stamp (or plain float seconds)."""
    if not raw:
        return None
    text = raw.strip()
    m = _LLAMA_UPTIME_RE.match(text)
    if m:
        return (
            int(m.group("m")) * 60.0
            + int(m.group("s"))
            + int(m.group("ms")) / 1_000.0
            + int(m.group("us")) / 1_000_000.0
        )
    try:
        return float(text)
    except ValueError:
        return None


@dataclass
class MetricRecord:
    """One consolidated request-level (or error) row across llama.cpp and Radiance."""

    record_type: str  # "request" | "error"
    request_id: str
    collected_at_utc: datetime
    started_at_utc: datetime | None = None
    stopped_at_utc: datetime | None = None
    engine_ts_start_raw: str | None = None
    engine_ts_stop_raw: str | None = None
    engine_uptime_start_s: float | None = None
    engine_uptime_stop_s: float | None = None

    # Engine & container
    engine: str = ""
    backend: str = ""
    target: str = ""
    engine_version: str | None = None
    engine_revision: str | None = None
    image: str | None = None
    image_id: str | None = None
    image_digest: str | None = None
    container_name: str = ""
    container_id: str = ""
    runtime: str = ""
    config_hash: str | None = None

    # Exact model identity
    model: str | None = None
    model_uri: str | None = None
    model_repo: str | None = None
    model_revision: str | None = None
    model_file: str | None = None
    model_format: str | None = None
    model_quant: str | None = None
    model_blob_sha256: str | None = None

    # Concurrency / overlapping requests (engine-agnostic)
    slot_id: int | None = None
    configured_parallel: int | None = None
    parallel_active: bool | None = None
    concurrent_requests_max: int | None = None
    overlapping_request_ids: str | None = None

    # Request shape & outcome
    request_kind: str | None = None
    finish_reason: str | None = None
    truncated: bool | None = None
    num_messages: int | None = None
    num_tools: int | None = None
    max_tokens_requested: int | None = None
    error_type: str | None = None
    error_message: str | None = None

    # Prompt / prefill metrics
    prompt_tokens: int | None = None
    prompt_tokens_cached: int | None = None
    prompt_cache_hit_ratio: float | None = None
    prompt_eval_ms: float | None = None
    prompt_ms_per_token: float | None = None
    prompt_tps: float | None = None

    # Decode / generation metrics + intra-request rolling variance
    eval_tokens: int | None = None
    reasoning_tokens: int | None = None
    reasoning_ratio: float | None = None
    eval_ms: float | None = None
    eval_ms_per_token: float | None = None
    eval_tps: float | None = None
    tg_3s_min: float | None = None
    tg_3s_max: float | None = None
    tg_3s_samples: int | None = None

    # End-to-end latency
    total_tokens: int | None = None
    total_ms: float | None = None
    wall_ms: float | None = None
    overhead_ms: float | None = None
    ttft_ms: float | None = None

    # Context, KV cache & cold start
    context_tokens_end: int | None = None
    n_ctx_slot: int | None = None
    context_utilization: float | None = None
    slot_select_reason: str | None = None
    slot_lcp_similarity: float | None = None
    kv_cache_keep_ratio: float | None = None
    cold_start: bool | None = None
    model_load_ms: float | None = None

    # Speculative decoding / drafting
    draft_mechanism: str | None = None
    draft_n_max: int | None = None
    draft_tokens_generated: int | None = None
    draft_tokens_accepted: int | None = None
    draft_acceptance_rate: float | None = None
    draft_mean_accepted_len: float | None = None

    # Kernel / graph stability (llama.cpp)
    graphs_reused: int | None = None
    graph_reallocs_same: int | None = None
    graph_reallocs_changed: int | None = None

    # Key runtime knobs & host hardware (no hostname)
    kv_cache_dtype: str | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    hardware_profile: str | None = None
    gpu_name: str | None = None
    gfx_target: str | None = None
    vram_mib: int | None = None
    host_ram_mib: int | None = None
    unified_memory: bool | None = None
    cpu_model: str | None = None
    cpu_cores: int | None = None
    cpu_threads: int | None = None
    cpu_governor: str | None = None
    cpu_epp: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def compute_request_overlaps(records: list[MetricRecord]) -> None:
    """Annotate every completed request row with peak concurrency and overlapping request IDs.

    Works identically across `llama-rocm`, `llama-vulkan`, and `radiance` using
    each request's `[started_at_utc, stopped_at_utc]` UTC interval.
    """
    reqs = [
        r
        for r in records
        if r.record_type == "request" and r.started_at_utc is not None and r.stopped_at_utc is not None
    ]
    if not reqs:
        return

    # Sort by start time for fast sweep.
    reqs.sort(key=lambda r: (r.started_at_utc or datetime.min.replace(tzinfo=timezone.utc), r.request_id))

    for i, cur in enumerate(reqs):
        s_i = cur.started_at_utc
        e_i = cur.stopped_at_utc
        if s_i is None or e_i is None:
            continue

        # Sweep-line events strictly within [s_i, e_i] to compute exact peak concurrency.
        events: list[tuple[datetime, int]] = [(s_i, 1), (e_i, -1)]
        overlapped_ids: list[str] = []

        for j, other in enumerate(reqs):
            if i == j:
                continue
            s_j = other.started_at_utc
            e_j = other.stopped_at_utc
            if s_j is None or e_j is None:
                continue
            if s_j >= e_i:
                break
            if e_j <= s_i:
                continue
            overlapped_ids.append(other.request_id)
            events.append((max(s_i, s_j), 1))
            events.append((min(e_i, e_j), -1))

        # Process ends (-1) before starts (+1) at identical timestamps so back-to-back
        # requests aren't counted as concurrent.
        events.sort(key=lambda ev: (ev[0], ev[1]))
        active_now = 0
        peak = 1
        for _, delta in events:
            active_now += delta
            if active_now > peak:
                peak = active_now

        cur.concurrent_requests_max = peak
        cur.parallel_active = peak > 1
        cur.overlapping_request_ids = ",".join(sorted(set(overlapped_ids))) if overlapped_ids else None
