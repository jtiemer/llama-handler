# Performance Metrics (`llama-handler metrics`)

`llama-handler metrics` parses container logs from **llama.cpp** (`llama-rocm`,
`llama-vulkan`) and **Radiance** (`radiance`) into a single, consolidated
**Apache Parquet** dataset for offline performance analysis (DuckDB, Polars,
Pandas, Arrow).

## Optional Dependency

Parquet export uses `pyarrow` as an optional dependency so minimal installs stay
lightweight:

```sh
# With uv (project/editable install)
uv pip install 'llama-handler[metrics]'
# Or in a repo checkout:
uv sync --extra metrics

# On Arch Linux
sudo pacman -S python-pyarrow
```

## Quickstart

```sh
# Incremental collection across ALL existing managed containers (default)
llama-handler metrics

# Collect a single target only
llama-handler metrics radiance

# Full dump from earliest available container logs up to now
llama-handler metrics --full

# Custom output directory or machine-readable JSON summary
llama-handler metrics --out ./metrics --json
```

Default output directory: **`~/.config/llama-handler/metrics/`** (overridable
via `--out` or `LLAMA_HANDLER_METRICS_DIR`).

## How Incremental vs `--full` Collection Works

Each invocation writes **one** Parquet file containing rows from all collected
containers, models, and engines (distinguished by `engine`, `backend`, `target`,
`container_id`, and `model*` columns):

| Mode | Filename | Behavior |
|---|---|---|
| **Incremental (default)** | `inference_metrics_YYYYMMDDTHHMMSSZ.parquet` | Scans existing non-full `*.parquet` files in the output directory, finds each `container_id`'s latest collected `stopped_at_utc` (plus seen `(container_id, request_id)` pairs), and writes **only newly completed requests and errors** up to the invocation UTC timestamp (`collected_at_utc`). If nothing new finished, no empty file is created. |
| **Full dump (`--full`)** | `inference_metrics_full_YYYYMMDDTHHMMSSZ.parquet` | Writes all completed requests and errors from the earliest available log line up to `collected_at_utc`. **Ignored by future incremental scans** so taking a full dump never shifts your incremental pickup window. |

There is **no separate cursor/state file**: incremental Parquet files are the
source of truth. Delete them to rebuild from whatever logs remain in the
containers. Benchmark windowed metrics live in `<metrics-dir>/benchmark/` and
are ignored by non-recursive incremental scans (see [benchmark.md](benchmark.md)).

> **Why full container logs are parsed internally:** Startup headers
> (`spawning server instance with args:`, `speculation: 'mtp'`, `n_slots`) and
> overlapping request intervals can start before the previous watermark. Full
> parsing preserves exact model identity, config, and overlap counts before
> slicing to new rows.

## Config Snapshots

To avoid repeating config columns on every row or duplicating YAML files across
runs, `llama-handler` writes **content-addressed config snapshots**:

1. For each container with new rows, builds a YAML envelope of what ran:
   - `models-config.yaml` (if present),
   - rendered `presets.ini` or `radiance.yaml`,
   - redacted `CreateCommand` and llama.cpp router worker CLI args (API
     keys/tokens → `<REDACTED>`, `$HOME` → `~`),
   - detected GPU & CPU hardware profile (no `hostname`).
2. Computes a 12-char SHA-256 fingerprint → **`config_hash`**.
3. Writes `~/.config/llama-handler/metrics/configs/<config_hash>.yaml` once per
   unique hash.
4. Embeds the snapshot JSON once in the Parquet schema metadata
   (`llama_handler.config_snapshot`) so copied `.parquet` files stay
   self-contained:

```python
import json, pyarrow.parquet as pq

meta = pq.read_schema("inference_metrics_20261213T183000Z.parquet").metadata
snapshots = json.loads(meta[b"llama_handler.config_snapshot"].decode())
print(list(snapshots.keys()))  # matches `config_hash` values in the table
```

## Exact Model Identification

Model aliases like `qwen4-35b-a3b-iq4r` can point to different quants or updated
uploads over time. Every row therefore records both the logical alias and the
exact model artifact:

- **`model_uri`**: Machine-independent Hugging Face URI resolved from container
  paths (`/models/...`, `/root/.cache/huggingface/...`) or `--hf-repo` against
  the local HF cache:
  `hf://<owner>/<repo>@<commit_sha>/<relative_file_path>`
  (or `file://<filename>` for non-HF local files).
- **`model_blob_sha256`**: Exact SHA-256 of the weights file, read in O(1) from
  the HF cache snapshot symlink (`../../blobs/<sha256>`) with zero file hashing.
- Decomposed columns for easy `GROUP BY`: `model`, `model_repo`,
  `model_revision`, `model_file`, `model_format` (`gguf`/`rad`/`safetensors`),
  `model_quant` (`UD-Q4_K_M`, `IQ4R-V4`, `Q4_K_M`, ...).

## Consolidated Schema & Engine Availability

All rows share one fixed Arrow schema (`record_type` is `"request"` for
completed generations and `"error"` for HTTP exceptions, server errors, or
aborted slots). Timestamps use container runtime RFC3339 `--timestamps`
normalized to **UTC** (`timestamp[us, tz=UTC]`), alongside engine-native
timestamps where emitted.

| Column Group | Columns | llama.cpp | Radiance |
|---|---|---|---|
| **Record & UTC clocks** | `record_type`, `request_id`, `collected_at_utc`, `started_at_utc`, `stopped_at_utc` | Yes | Yes |
| **Engine clocks** | `engine_ts_start_raw`, `engine_ts_stop_raw`, `engine_uptime_start_s`, `engine_uptime_stop_s` | Yes (base-60 `MMMM.SS.mmm.uuu`) | `null` |
| **Engine & container** | `engine`, `backend`, `target`, `engine_version`, `engine_revision`, `image`, `image_id`, `image_digest`, `container_name`, `container_id`, `runtime`, `config_hash` | Yes (OCI labels) | Yes (OCI labels) |
| **Model identity** | `model`, `model_uri`, `model_repo`, `model_revision`, `model_file`, `model_format`, `model_quant`, `model_blob_sha256` | Yes | Yes |
| **Concurrency & overlaps** | `slot_id`, `configured_parallel`, `parallel_active`, `concurrent_requests_max`, `overlapping_request_ids` | Yes (`slot_id` + overlaps) | Yes (`slot_id=null` + overlaps) |
| **Prompt / prefill** | `prompt_tokens`, `prompt_eval_ms`, `prompt_ms_per_token`, `prompt_tps`, `prompt_tokens_cached`, `prompt_cache_hit_ratio` | Prompt timing yes; `cached` `null` | Yes (exact `cache` tokens) |
| **Decode & variance** | `eval_tokens`, `eval_ms`, `eval_ms_per_token`, `eval_tps`, `reasoning_tokens`, `reasoning_ratio`, `tg_3s_min`, `tg_3s_max`, `tg_3s_samples` | Decode + 3s rolling `tg_3s_*`; `reasoning_*` `null` | Decode + `reasoning_*`; `tg_3s_*` `null` |
| **End-to-end latency** | `total_tokens`, `total_ms`, `wall_ms`, `overhead_ms`, `ttft_ms` | Yes | Yes |
| **Context, KV & cold start** | `context_tokens_end`, `n_ctx_slot`, `context_utilization`, `truncated`, `finish_reason`, `slot_select_reason`, `slot_lcp_similarity`, `kv_cache_keep_ratio`, `cold_start`, `model_load_ms` | All yes | Context, `finish_reason`, `cold_start`, `model_load_ms` (`slot_*` `null`) |
| **Request shape & errors** | `request_kind`, `num_messages`, `num_tools`, `max_tokens_requested`, `error_type`, `error_message` | Errors yes; shape `null` | Yes |
| **Speculative decoding** | `draft_mechanism`, `draft_n_max`, `draft_tokens_generated`, `draft_tokens_accepted`, `draft_acceptance_rate`, `draft_mean_accepted_len` | All yes | `draft_mechanism` & `draft_n_max` from startup; per-request counts `null` |
| **Graph stability** | `graphs_reused`, `graph_reallocs_same`, `graph_reallocs_changed` | Yes | `null` |
| **Knobs & hardware** | `kv_cache_dtype`, `batch_size`, `ubatch_size`, `hardware_profile`, `gpu_name`, `gfx_target`, `vram_mib`, `host_ram_mib`, `unified_memory`, `cpu_model`, `cpu_cores`, `cpu_threads`, `cpu_governor`, `cpu_epp` | Yes (no `hostname`) | Yes (no `hostname`) |

> **Verified engine logging notes:**
> - **llama.cpp** (default `-lv 3`) does not emit `reasoning_tokens`,
>   `prompt_tokens_cached`, or `num_messages`/`num_tools` in server logs.
> - **Radiance** (default `log: info`) does not emit per-request draft
>   acceptance counts in `req ... done` lines (cumulative counters are only on
>   `/metrics` or `server.live: true`).

## Example Analysis Queries (DuckDB)

```sql
-- 1. Compare engines & models side-by-side (solo vs parallel)
SELECT
  engine,
  backend,
  model_file,
  model_quant,
  parallel_active,
  COUNT(*) AS requests,
  ROUND(AVG(eval_tps), 1) AS avg_decode_tps,
  ROUND(AVG(prompt_tps), 1) AS avg_prefill_tps,
  ROUND(AVG(ttft_ms), 1) AS avg_ttft_ms,
  ROUND(AVG(draft_acceptance_rate) * 100, 1) AS avg_draft_accept_pct
FROM read_parquet('~/.config/llama-handler/metrics/inference_metrics_[0-9]*.parquet')
WHERE record_type = 'request'
GROUP BY ALL
ORDER BY engine, model_file, parallel_active;

-- 2. Inspect overlapping/concurrent requests regardless of engine
SELECT
  started_at_utc,
  stopped_at_utc,
  engine,
  request_id,
  concurrent_requests_max,
  overlapping_request_ids,
  ROUND(eval_tps, 1) AS decode_tps,
  config_hash
FROM read_parquet('~/.config/llama-handler/metrics/inference_metrics_[0-9]*.parquet')
WHERE record_type = 'request' AND parallel_active = TRUE
ORDER BY started_at_utc DESC
LIMIT 20;

-- 3. Decode throughput degradation vs KV context depth
SELECT
  engine,
  model_quant,
  CAST(FLOOR(context_tokens_end / 16384) * 16384 AS BIGINT) AS ctx_bucket,
  COUNT(*) AS n,
  ROUND(AVG(eval_tps), 1) AS avg_decode_tps,
  ROUND(AVG(tg_3s_min), 1) AS avg_3s_floor_tps
FROM read_parquet('~/.config/llama-handler/metrics/inference_metrics_[0-9]*.parquet')
WHERE record_type = 'request' AND parallel_active = FALSE
GROUP BY ALL
ORDER BY engine, ctx_bucket;
```
