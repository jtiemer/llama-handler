# Usage

Detailed command reference, configuration schema, and package architecture.
Quickstart: [../README.md](../README.md).
Hardware & platform matrix: [compatibility.md](compatibility.md).

## Install

Requires Python 3.10+, [podman](https://podman.io), and [`uv`](https://docs.astral.sh/uv/).

```sh
# Editable tool install into ~/.local/bin/llama-handler
uv tool install --editable .

# Development environment + tests
uv sync --group dev
uv run pytest
```

Arch Linux AUR package: [`packaging/aur/PKGBUILD`](../packaging/aur/PKGBUILD) (`llama-handler-git`).

## Global flags and environment

`--host`, `--port`, `--hf-cache`, `--preset-file`, `--config`, and
`--hardware-profile` are accepted **before or after** any subcommand.

| Variable | Default | Meaning |
|---|---|---|
| `LLAMA_HANDLER_HOST` | `127.0.0.1` | Server API host |
| `LLAMA_HANDLER_PORT` | `8080` | Shared host port across all engines |
| `LLAMA_HANDLER_HF_CACHE` | `~/.cache/huggingface` | HF cache directory mounted into containers |
| `LLAMA_HANDLER_CONFIG` | `~/.config/llama-handler/models-config.yaml` | Master YAML config |
| `LLAMA_HANDLER_METRICS_DIR` | `~/.config/llama-handler/metrics` | Parquet performance metrics directory |
| `LLAMA_HANDLER_HEALTH_TIMEOUT` | `auto` (`30s` llama / `45s` radiance) | Health-gate timeout override in seconds |
| `LLAMA_HANDLER_RUNTIME` | `auto` | Container runtime override (`auto`, `podman`, `docker`) |
| `RADIANCE_IMAGE` | `docker.io/stilldeadcode/radiance:latest` | Radiance container image |
| `RADIANCE_API_KEY` | *(unset)* | Optional Radiance auth token (keyless on loopback; required with `--lan` unless `--allow-keyless-lan`) |

Run `llama-handler capabilities` for the live argparse-generated reference.

## Master YAML (`~/.config/llama-handler/models-config.yaml`)

See [`examples/models-config.yaml`](../examples/models-config.yaml) for the
complete annotated skeleton (`llama-handler config init` copies it into place).

### How Jinja2 rendering works

- **`presets.ini` (`presets.ini.j2`)**: Written into the mounted HF cache
  directory (`~/.cache/huggingface/presets.ini`) with a warning banner not to
  edit it manually.
  - **Mtime guard**: If `presets.ini` already exists and has `mtime >= mtime(models-config.yaml)`,
    `llama-handler` skips rewriting it unless `--force-render` / `config render --force`
    or an explicit CLI `--parallel` override is passed.
- **`radiance.yaml` (`radiance.yaml.j2`)**: Written to
  `~/.config/llama-handler/generated/radiance.yaml` and bind-mounted read-only
  at `/etc/radiance/radiance.yaml`.
  - Model path shorthands:
    - `hf:<owner>/<repo>:<file>` resolves the latest cached snapshot under
      `hf_cache/hub/models--...` to `/models/models--...`.
    - `hf:<owner>/<repo>` resolves a single `.rad` file or snapshot directory.
    - `hf_hub:<rel>` maps to `/models/<rel>`.
    - `/models/...` passes through verbatim.

### Hardware profile overrides

Both global sections (`llama.profiles`, `radiance.profiles`) and per-model
blocks (`models.<name>.llama.profiles`, `models.<name>.radiance.profiles`) can
specify profile-specific overrides (`r9700`, `strix-halo`, `generic`). Setting
a key to `null` removes it for that profile.

On unified-memory APUs (`strix-halo`):
- `override-tensor` (CPU offload) is stripped from llama.cpp presets unless
  explicitly set under `profiles.strix-halo`.
- Radiance `placement: expert_tiered` collapses to `placement: vram`, and
  `prefix-cache-mib` is omitted so RAM isn't double-charged.
- `llama-rocm` containers receive `HSA_ENABLE_SDMA=0`, `GPU_MAX_HEAP_SIZE=100`,
  `GPU_MAX_ALLOC_PERCENT=100`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`.

## Commands

### `use` / `switch` `<target>`

One-command engine activation for `llama-rocm` (alias `rocm`), `llama-vulkan`
(alias `vulkan`), or `radiance`:

1. Renders `presets.ini` or `radiance.yaml` from the master YAML (honoring the
   mtime guard).
2. Inspects any other running managed container for active requests:
   - **llama.cpp**: checks `/models` and per-model `/slots?model=<id>` (`is_processing`).
   - **Radiance**: checks `/admin/fleet` (`in_flight`, `waiting`, `loading`) with
     `/load` fallback.
3. Stops idle sibling containers automatically; refuses with a warning and
   non-zero exit if busy (pass `--force` to override).
4. Starts the target container (creating it automatically if it does not exist
   yet) and waits on `/health`.

### `create`, `start`, `stop`, `restart`, `remove`, `logs`, `update`

- `create <target>`: Creates and starts the container (`--replace`, `--parallel`,
  `--lan`, `--restart`, `--models-max`, `--memory-margin`, `--max-ram-gb`,
  `--gpu`, `--seccomp`, `--extra`, `--force`, `--force-render`, `--health-timeout`).
  On discrete GPUs, `--memory-margin` defaults to `hardware.min_vram_free_mib`
  (2048 MiB; pass `0` to disable), and container RAM is capped via `--memory`
  according to `hardware.min_ram_free_mib` / `hardware.max_llm_ram_mib`.
  Before starting/switching, `llama-handler` checks whether the target port is
  free and waits cleanly if lingering kernel TCP `TIME_WAIT` sockets are still
  clearing (failing fast if another active listener owns the port).
- `start <target>`: Starts an existing container (auto-creates unless `--no-create`),
  stopping idle sibling containers first.
- `stop <target>` / `restart <target>`: Idle-checked (`--force` overrides).
- `remove <target>` (`rm`): `podman rm -f`.
- `logs <target>`: `--tail N`, `-f/--follow`.
- `metrics [target] [--out DIR] [--full] [--json]`: Collects request-level
  performance metrics and errors across all existing managed containers (or a
  single target) into `~/.config/llama-handler/metrics/inference_metrics_<UTC>.parquet`
  (incremental by default, reading watermarks from existing non-full Parquet
  files) with content-addressed config snapshots under `configs/<hash>.yaml`.
  Requires optional `pyarrow` (`uv pip install 'llama-handler[metrics]'` or
  `pacman -S python-pyarrow`). See [metrics.md](metrics.md).
- `update <target>`: Pulls the latest image and recreates (replays saved
  `CreateCommand` unless `--reset-args`; accepts absolute `/usr/bin/podman`
  paths too).

### Radiance container details

- Runs with `--network host`, `--init`, `--ulimit memlock=-1`,
  `--annotation run.oci.keep_original_groups=1`, `/dev/kfd`, `/dev/dri`, and
  `--stop-timeout 60`.
- Binds `127.0.0.1:<port>` by default so Radiance's keyless loopback admin guard
  works directly without NAT masking the client socket.
- `--lan` binds `0.0.0.0:<port>` and requires `RADIANCE_API_KEY` in the
  environment (passed via `-e RADIANCE_API_KEY`, never embedded in the YAML or
  container argv) unless `--allow-keyless-lan` is passed.
- `--seccomp` accepts `unconfined` (default), `bundled` (uses the packaged
  `seccomp-radiance.json` allowing `io_uring` + NUMA calls), or an absolute
  host path.

### `models`, `load`, `unload`, `reload`, `parallel`

All model commands auto-detect whether `llama.cpp` or `Radiance` is answering
on `--host:--port` (falling back to any running container's published port).

- `models` (`list`, `ls`): Normalized table for whichever engine is live.
  `--scan` scans `hf_cache/hub/` offline and lists GGUF / RAD / checkpoint repos
  with compatible engines.
- `models add <owner/repo> [--include PATTERN] [--revision REV]`: Verifies `hf`
  (or legacy `huggingface-cli`) is installed and authenticated (`hf auth whoami`),
  then starts a detached background download into `<hf_cache>/hub` logging to
  `<hf_cache>/<owner>--<repo>.download.log`.
- `load <index|id>`: Loads on llama.cpp (`/models/load`) or Radiance
  (`/admin/models/:id/load?wait=0`) and polls until `loaded` / `resident`.
- `unload <index|id>`: Unloads (`--park` parks in host RAM on Radiance).
- `reload [index|id]`: Re-renders config from master YAML, reloads on the live
  server (`/models?reload=1` or `/admin/reload`), and optionally cycles a model.
- `parallel <N> [model]`: On Radiance, live-updates `max-in-flight` via
  `/admin/max-in-flight` (or per-model). On llama.cpp, re-renders `presets.ini`
  with `parallel = N` and reloads presets.

### `config init|memory|render|scan|show`

- `config init [--force] [--non-interactive] [--min-vram-gb G] [--min-ram-free-gb G] [--max-llm-ram-gb G]`:
  Writes `models-config.yaml` and (on an interactive TTY) prompts for desktop
  VRAM headroom (default 2 GiB), host RAM reserve for OS/apps (default 16 GiB),
  and max LLM container RAM (default 32 GiB; `0` = unlimited). On first
  interactive invocation of `use`/`create`/`start`/`config render|show`, this
  setup also runs automatically once if the memory reserve keys are missing.
- `config memory [--min-vram-gb G] [--min-ram-free-gb G] [--max-llm-ram-gb G]`:
  Reconfigure desktop VRAM and system RAM reserves/caps in `models-config.yaml`
  (preserving comments).
- `config render [--engine all|llama|radiance] [--parallel N] [--force]`:
  Renders Jinja2 templates on demand (applies `fit-target` in `presets.ini` and
  `gpu-headroom-mib` / `host-headroom-mib` / `host-mib` in `radiance.yaml`).
- `config scan [--json]`: Scans the HF cache directory.
- `config show`: Prints resolved paths, hardware profile, parallelism, and
  configured models.

## Package architecture (`src/llama_handler/`)

| Module | Responsibility |
|---|---|
| `common.py` | Constants, `TARGETS` / aliases (`llama-rocm`, `llama-vulkan`, `radiance`), `die`, `run_cmd` |
| `hardware.py` | Sysfs/KFD/DRM detection and `r9700` / `strix-halo` / `generic` profiles |
| `config.py` | Master YAML loading, HF cache scanner, snapshot resolution, Jinja2 renderers, mtime guard |
| `http_client.py` | Resilient stdlib JSON HTTP client (catches `HTTPError`, `URLError`, raw `OSError`, `JSONDecodeError`) |
| `engines.py` | Unified llama.cpp & Radiance API adapters, live engine detection, busy/idle checks |
| `container.py` | Runtime autodetection (`podman`/`docker`), inspect/port helpers, command builders, idle-gated switching, seccomp resolution |
| `hf.py` | Hugging Face CLI (`hf` / `huggingface-cli`) auth check and detached background downloads (`models add`) |
| `metrics.py` | Log parsers (llama.cpp + Radiance), model URI/SHA-256 identity, config snapshots, overlap sweep, incremental Parquet export |
| `cli.py` | Argparse tree, command dispatch, generated `capabilities`, clean `BrokenPipeError` exit |
| `data/` | `seccomp-radiance.json`, `gemma3.jinja`, `models-config.example.yaml` |
