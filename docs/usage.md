# Usage

Full CLI flags, environment variables, `models-config.yaml` schema, and package layout.
Setup & Install: [setup.md](setup.md) · Compatibility & GPU profiles: [compatibility.md](compatibility.md) ·
Architecture & ADRs: [architecture/overview.md](architecture/overview.md) · Reverse proxy: [reverse-proxy.md](reverse-proxy.md) ·
Metrics: [metrics.md](metrics.md) · Benchmark: [benchmark.md](benchmark.md).

## Global Flags & Environment Variables

Global flags work **before or after** any subcommand:
`--host`, `--port`, `--hf-cache`, `--preset-file`, `--config`,
`--hardware-profile {auto,r9700,strix-halo,generic}`, `--runtime {auto,podman,docker}`.
`llama-handler --version` prints Variant A version and ISO-8601 git provenance (e.g.
`llama-handler 0.3.0 (c786f84, 2026-12-21T03:33:00+01:00)` on clean release tags, or
`llama-handler 0.3.0-cf1e6a5 (17 commits ahead of v0.3.0 (c786f84), 2026-12-25T23:09:14+01:00)`
on post-release checkouts, baked at build time for wheel/AUR installs). Terminal colors honor
`NO_COLOR` / `FORCE_COLOR`.

| Variable | Default | Meaning |
|---|---|---|
| `LLAMA_HANDLER_HOST` | `127.0.0.1` | Server API host |
| `LLAMA_HANDLER_PORT` | `8080` | Shared host port across engines (validated `1..65535`) |
| `LLAMA_HANDLER_HF_CACHE` | `~/.cache/huggingface` | Host HF cache mounted into containers |
| `LLAMA_HANDLER_CONFIG` | `$XDG_CONFIG_HOME/llama-handler/models-config.yaml` | Master YAML config |
| `LLAMA_HANDLER_METRICS_DIR` | `$XDG_CONFIG_HOME/llama-handler/metrics` | Parquet metrics & config snapshot directory |
| `LLAMA_HANDLER_HEALTH_TIMEOUT` | `auto` (`30s` llama / `45s` radiance) | Health-gate timeout override in seconds |
| `LLAMA_HANDLER_RUNTIME` | `auto` | Container runtime (`auto`, `podman`, `docker`) |
| `LLAMA_HANDLER_NETWORK` | *(unset)* | Optional shared user-defined container network (e.g. `llama-paddock`) |
| `LLAMA_HANDLER_NON_INTERACTIVE` | *(unset)* | Set `1`/`true`/`yes` to suppress TTY first-run prompts |
| `LLAMA_HANDLER_ROCM_IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-rocm` | Override `llama-rocm` container image |
| `LLAMA_HANDLER_VULKAN_IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-vulkan` | Override `llama-vulkan` container image |
| `RADIANCE_IMAGE` | `docker.io/stilldeadcode/radiance:latest` | Override `radiance` container image |
| `RADIANCE_API_KEY` | *(unset)* | Optional Radiance API key (required with `--lan` unless `--allow-keyless-lan`) |
| `RADIANCE_GPU` | *(unset)* | Fallback `ROCR_VISIBLE_DEVICES` index for Radiance |
| `RADIANCE_SECCOMP` | `unconfined` | Fallback Radiance seccomp (`unconfined`, `bundled`, or JSON path) |

`XDG_CONFIG_HOME` defaults to `~/.config`. Run `llama-handler capabilities [cmd]` for live argparse help.

## Master YAML (`models-config.yaml`)

Annotated skeleton: [`examples/models-config.yaml`](../examples/models-config.yaml) (`llama-handler config init`).

### Memory Reserves & First-Run Setup

Under `hardware:` in `models-config.yaml`:

| Key | Default | Enforcement |
|---|---|---|
| `min_vram_free_mib` | `2048` (2 GiB) | Radiance `memory.gpu-headroom-mib` (`4096` floor on Strix Halo); llama.cpp `fit-target` in `presets.ini` + default `--models-memory-margin` on discrete GPUs |
| `min_ram_free_mib` | `16384` (16 GiB) | Radiance `memory.host-headroom-mib`; bounds container RAM to `host_ram - min_ram_free_mib` on smaller hosts |
| `max_llm_ram_mib` | `32768` (32 GiB; `null`/`0` = unlimited) | Radiance `memory.host-mib` + container `--memory` cap (`min(max_llm_ram_mib, host_ram - min_ram_free_mib)`) |

On the first interactive TTY invocation of `use`, `create`, `start`, `config render`, or `config show` (when `models-config.yaml` is missing or lacks these 3 keys), `llama-handler` prompts once and saves the values in place (preserving comments). Reconfigure anytime with `llama-handler config memory`.

### Jinja2 Rendering & Hardware Overrides

- **`presets.ini`** (`~/.cache/huggingface/presets.ini`): Written atomically with a do-not-edit banner. Resolves `hf-repo` entries (including quant tags and multi-shard GGUF files) strictly to cached files under `/root/.cache/huggingface/hub/...` and omits uncached models so `llama-server` never downloads weights internally. **Mtime guard**: skipped if `mtime(presets.ini) >= mtime(models-config.yaml)` unless `--force-render`, `config render --force`, or `--parallel` is passed.
- **`llama-webui.json`** (`~/.config/llama-handler/generated/llama-webui.json`): Rendered when `llama.webui:` is set in `models-config.yaml` (or imported via `llama-handler config import-webui <file.json>`), mounted via its parent directory read-only at `/etc/llama-handler`, and passed to `llama-server` via `--webui-config-file /etc/llama-handler/<filename>`.
- **`radiance.yaml`** (`~/.config/llama-handler/generated/radiance.yaml`): Written atomically and mounted via its parent directory read-only at `/etc/radiance` (so live `reload` sees atomic `os.replace()` updates without restarting the container). Model path shorthands:
  - `hf:<owner>/<repo>:<file>` / `hf:<owner>/<repo>` → resolves latest snapshot under `hf_cache/hub/models--...` to `/models/...` (omitted with a warning if not cached; never emits raw HF repo IDs)
  - `hf_hub:<rel>` → `/models/<rel>` · `/models/...` → verified under `hf_cache/hub`
- **HF-only downloads & deferred config updates**: Containers mount `<hf_cache>` read-only with `HF_HUB_OFFLINE=1` so neither Radiance nor llama.cpp downloads models internally. When `use`, `start`, `create`, or `load` encounters an uncached model, `llama-handler` warns, offers to start a detached background `hf download --cache-dir <hf_cache>/hub`, and—regardless of that answer—offers starting an alternative cached model/engine. While downloads run, container `start`/`stop`/`restart` keep working normally; `radiance.yaml` and `presets.ini` are updated automatically only once a download succeeds.
- **Profile overrides** (`profiles.<r9700|strix-halo|generic>` under `llama`, `radiance`, or per-model blocks; `null` deletes a key). On `strix-halo` (unified memory): strips llama `override-tensor`, collapses Radiance `placement: expert_tiered` → `all_vram`, drops `prefix-cache-mib`, and injects ROCm UMA env vars (`HSA_ENABLE_SDMA=0`, `GPU_MAX_HEAP_SIZE=100`, `GPU_MAX_ALLOC_PERCENT=100`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`).
- **Dynamic CPU performance mode** (`hardware.cpu_performance_mode: auto | on | off`, default `auto`): Automatically switches CPU frequency scaling to `performance` when a container starts and restores the prior setting when no managed container remains running (no flapping across engine switches). Supports writable sysfs (`energy_performance_preference` / `scaling_governor`), `powerprofilesctl`, and `tuned-adm` — see [`docs/setup.md#one-time-linux-host-setup`](setup.md#one-time-linux-host-setup) for the one-time `tmpfiles.d` and `RLIMIT_MEMLOCK` host setup.
- **Radiance PCIe link-width mask** (`radiance.pcie_link_width_mask:` with positive integer `width`, default `16`, and `sysfs_paths:` entries matching `/sys/devices/.../max_link_width`): Generates `pcie_max_link_width_<width>` next to `radiance.yaml` and bind-mounts it read-only over each existing listed sysfs hop inside the Radiance container (for asymmetric-link multi-GPU boards where `rad_rank_cards()` would otherwise invert VRAM-balancing `expert-split` placement).

## Commands

### Container Lifecycle

Shared create/switch flags: `--parallel/-P N`, `--models-max N` (llama, default `1`), `--memory-margin MiB` (llama, default `min_vram_free_mib` on discrete GPUs; `0` disables), `--max-ram-gb G` (`0` = unlimited), `--lan`, `--network NAME` (e.g. `llama-paddock`; `default` opts out of YAML `network:`), `--allow-keyless-lan` (Radiance), `--restart [always|on-failure|no|unless-stopped]`, `--gpu/--device <INDEX|apu|cpu|auto>` (unified across all engines: `ROCR_VISIBLE_DEVICES`, `GGML_VK_VISIBLE_DEVICES`, CPU-only `--n-gpu-layers 0`, or Strix Halo APU), `--seccomp [unconfined|bundled|PATH]` (Radiance), `--no-webui` (llama; also configurable via `llama.no_webui: true`), `--extra FLAGS` (repeatable, `shlex.split`), `--force`, `--force-render`, `--health-timeout S`, `--download-missing`, `--no-download`, `--dry-run`.

| Command | Behavior |
|---|---|
| `use` (`switch`) `<target> [model]` `[--replace]` | Renders config, stops idle sibling (refuses if busy unless `--force`), waits for port/`TIME_WAIT`, creates or starts target, health-gates `/health`, and optionally loads `[model]`. Supports `--dry-run`. On already-running Radiance with `--parallel N`, applies live without restart. |
| `create <target> [model] [--replace]` | Creates & starts target container (optionally loading `[model]`); fails if exists unless `--replace`. Supports `--dry-run`. |
| `start <target> [model] [--no-create]` | Starts existing container (auto-creates unless `--no-create`), idle-checked sibling stop, port wait, health-gate, optional `[model]` load. Supports `--dry-run`. |
| `stop <target> [--force]` | Stops container; checks live requests first unless `--force`. |
| `restart <target> [model] [--force] [--dry-run] [--health-timeout S]` | Re-renders config, idle-checked restart, health-gates published port, optionally loads `[model]`. |
| `remove` (`rm`) `<target>` | Removes the managed container or its Quadlet unit. |
| `logs <target> [--tail N] [-f]` | Shows last `N` lines (default `50`) or streams with `-f/--follow`. |
| `update <target> [--image REF] [--start\|--no-start] [--reset-args] [--dry-run]` | Pulls the configured (or `--image`) image and—for floating tags like `:latest` / `:server-rocm` / `:server-vulkan`—also resolves and pulls the most recent matching version tag (deduplicated by digest). **Preserves prior container state**: running targets are idle-checked (refused if busy unless `--force`), recreated, started, and health-gated; stopped containers are recreated stopped (`<runtime> create`) without disrupting running siblings; non-existent targets only pull the image. Override with `--start` or `--no-start`. Replays saved podman `CreateCommand` (updating the image tag and toggling `run -d` ↔ `create`) unless `--reset-args`; warns on ignored rebuild-only flags. |
| `status [--json]` | Lists all 3 containers, runtime, published ports, live engine reachability, isolated Web UI URL, active/sleeping/parked models, busy/idle count, and any active background HF downloads. |
| `open` (`ui`) `[--print]` | Opens (or prints) the active engine's Web UI using distinct loopback origins (`http://127.0.0.1:<port>/` for llama.cpp vs `http://localhost:<port>/` for Radiance) so browser caches / Service Workers never collide across engine switches. |
| `hardware` (`hw`) `[--json]` | Prints detected AMD GPU profile, GFX target, VRAM/RAM, parallelism, and tuning notes. |
| `completion [bash\|zsh\|fish\|install] [--shell auto\|bash\|zsh\|fish] [--rc]` | Bare `completion` prints group help (exit `0`). Prints dynamic tab-completion script (with collision-safe guarded `lha` alias that yields if an external `lha` exists on `$PATH`) or installs user-local completions. Pass `--rc` to idempotently add startup activation to `~/.bashrc` / `~/.zshrc` (Fish also writes `conf.d/llama-handler.fish` automatically). Engine-filtered model completion and live sysfs-probed hardware completion run via fast `llama-handler _complete` (<50 ms). |
| `help [cmd [subcmd]]` | Prints top-level grouped help (also printed on bare `llama-handler` with no arguments), or full `--help` for a specific command / nested subcommand (e.g. `help config render`). |
| `version [--json]` | Prints version and git commit provenance (same as `--version`), or structured JSON with `--json`. |

The existing lifecycle commands automatically select their backend; no additional Quadlet command is required. With Podman and a working user systemd manager, `create`/`start`/`stop`/`restart`/`remove`/`update` manage `~/.config/containers/systemd/<target>.container` units and keep replay metadata under `~/.config/llama-handler/lifecycle/`. Without that combination, the same commands use ordinary Podman or Docker containers. Quadlet logs are read through `journalctl`, while stopped units retain inspect-shaped metadata for status and update operations.

**Port readiness & health gate:** Before creating/starting/replaying, `llama-handler` probes the target port: active listeners fail fast after a 5s teardown grace; lingering kernel TCP `TIME_WAIT` sockets are waited out cleanly. Post-start `/health` polling (`30s` llama, `45s` radiance, or `--health-timeout`) aborts immediately with container logs if the container exits.

### Radiance Container Details

Runs with `--network host` by default, `--init`, `--ulimit memlock=-1`, `--stop-timeout 60`, `/dev/kfd`, `/dev/dri`, and podman group propagation (`--annotation run.oci.keep_original_groups=1`, or `--group-add <render/video>` on Docker). Binds `127.0.0.1:<port>` by default so keyless loopback admin routes work directly; `--lan` binds `0.0.0.0:<port>` and requires `RADIANCE_API_KEY` (passed via `-e RADIANCE_API_KEY`, never embedded in YAML/argv) unless `--allow-keyless-lan` is set.

### TLS / HTTPS Reverse Proxy (`llama-handler reverse-proxy` & `--network llama-paddock`)

For TLS-terminated access (both `localhost` and remote LAN/VPN clients) with Bearer authentication, blocked admin routes, unified active-engine `/v1/*` routing, and fail-fast HTTP `503` responses when a backend container is stopped, set `network: llama-paddock` in `models-config.yaml` (or pass `--network llama-paddock` / `LLAMA_HANDLER_NETWORK=llama-paddock`) and run `llama-handler reverse-proxy init|start|export-ca|verify`. See [docs/reverse-proxy.md](reverse-proxy.md) for setup, CA trust, verification, and key rotation.

### Model & Parallelism Commands

Auto-detect whether `llama.cpp` or `Radiance` is answering on `--host:--port` (falling back to any running container's published port). Exact model ID matches take precedence over 1-based numeric indices.

| Command | Behavior |
|---|---|
| `models` (`list`, `ls`) `[--reload] [--json]` | Normalized model table (or raw JSON) from live server. |
| `models --scan [--json]` | Offline scan of `<hf_cache>/hub/` classifying GGUF, RAD, and checkpoint repos. |
| `models add <owner/repo> [--include PAT] [--revision REV]` | Verifies `hf` (or `huggingface-cli`) login, then launches detached background download into `<hf_cache>/hub` logging to `<hf_cache>/<owner>--<repo>.download.log`. |
| `load <index\|id> [--no-wait] [--timeout S] [--download-missing\|--no-download]` | Loads model (`/models/load` or `/admin/models/:id/load?wait=0`) and polls until `loaded`/`resident` (default timeout `180s`). If `<id>` matches an uncached model in `models-config.yaml`, warns, offers a background `hf` download, and offers loading/switching to a cached alternative. |
| `unload <index\|id> [--park] [--no-wait] [--timeout S]` | Unloads model (`--park` parks in host RAM on Radiance; default timeout `60s`). |
| `reload [index\|id] [--force-render] [--no-wait] [--timeout S]` | Re-renders & reloads config on live server; with a target, cycles unload → reload → load (fails cleanly if model vanished from config). |
| `parallel <N> [model]` | Radiance: live `POST /admin/max-in-flight` (or per-model). llama.cpp: re-renders `presets.ini` with `parallel = N` and reloads presets. |

### Config & Metrics Commands

| Command | Behavior |
|---|---|
| `config init [--force] [-y] [--min-vram-gb G] [--min-ram-free-gb G] [--max-llm-ram-gb G]` | Writes skeleton `models-config.yaml` and runs memory reserve setup (unless `-y`/non-TTY). |
| `config memory [-y] [--min-vram-gb G] [--min-ram-free-gb G] [--max-llm-ram-gb G]` | Updates memory reserves in `models-config.yaml` preserving comments. |
| `config render [--engine all\|llama\|radiance] [--parallel N] [--lan] [--network NAME] [--force] [--download-missing]` | Renders `presets.ini`, `llama-webui.json` (if configured), and/or `radiance.yaml` on demand; warns and omits uncached models without auto-downloading unless `--download-missing` is passed. Bare `config` prints group help (exit `0`). |
| `config import-webui <file.json>` | Imports an exported llama.cpp Web UI settings JSON into `llama.webui` in `models-config.yaml` and renders `llama-webui.json`. |
| `config scan [--json]` | Alias for `models --scan`. |
| `config show [--json]` | Prints resolved config paths, hardware profile, parallelism, VRAM/RAM reserves, effective container RAM cap, and configured models. |
| `metrics [target] [--out DIR] [--full] [--json]` | Incremental (or `--full`) request + error Parquet metrics across all existing containers (or one target) with content-addressed config snapshots. Requires `pyarrow`. See [metrics.md](metrics.md). |

## Package Architecture

| Module (`src/llama_handler/`) | Responsibility |
|---|---|
| `common.py` | Constants, env parsers, `TARGETS` / aliases, `die`, `run_cmd` |
| `hardware.py` | Sysfs/KFD/DRM/CPU detection, `r9700`/`strix-halo`/`generic` profiles, `MemoryReserves` |
| `cpu_power.py` | Rootless dynamic CPU `performance` governor/EPP switching & state restore (`powerprofilesctl`, `tuned-adm`, sysfs) |
| `config.py` | YAML 1.2 master config loader, memory reserve prompt/persistence, HF cache + GGUF arch scanner, atomic `0o644` Jinja2 renderers, mtime guard |
| `http_client.py` | Stdlib `http.client.HTTPConnection` JSON client (avoids server-side `TIME_WAIT`, handles transient resets/HTTP/JSON errors) |
| `engines.py` | Unified llama.cpp & Radiance API adapters, live engine detection, busy/idle checks, status polling |
| `container.py` | Runtime autodetection (`podman`/`docker`), TCP port/`TIME_WAIT` probe & wait, command builders (`run -d` / `create`, `--network`), Podman `CreateCommand` rewriter, idle-gated switching |
| `lifecycle.py` | Internal Podman Quadlet/Docker lifecycle backend, unit rendering, stopped-state metadata, and backend-aware log commands |
| `images.py` | OCI image reference parsing, local digest inspection, and OCI Distribution v2 latest version-tag resolution & pulling |
| `hf.py` | `hf` / `huggingface-cli` auth check, detached & managed background downloads (`models add`, deduplication, active-job tracking, and deferred atomic config updates on completion) |
| `metrics/` | Package: `records.py`, `identity.py`, `containers.py`, `redact.py`, `llama_logs.py`, `radiance_logs.py`, `parquet.py`, and `__init__.py` (`collect_metrics`) |
| `reverse_proxy/` | First-class Caddy TLS reverse-proxy CLI (`core.py`, `cli.py`) and bundled `assets/` (`Caddyfile`, `caddy-llm.container`, `compose.yaml`, `proxy.env.example`) |
| `_entry.py` | Lightweight CLI entrypoint with fast `_complete` dispatch bypassing heavy imports |
| `completion.py` | Dynamic Bash/Zsh/Fish tab-completion engine, engine-filtered model lookup, live sysfs hardware completion, `completion install`, and `$PATH` collision-checked `lha` alias |
| `version.py` | Variant A git/build-time ISO-8601 commit provenance formatter for `--version` / `version --json` |
| `cli/` | Package: `main.py` (grouped help, `SmartArgumentParser`, argparse tree), `style.py` (TTY/`NO_COLOR` ANSI styling), `helpers.py`, `containers.py`, `models.py`, `config_cmd.py`, `metrics_cmd.py`, `hardware_cmd.py` |
| `data/` | `seccomp-radiance.json`, `gemma3.jinja`, `models-config.example.yaml` |
| `templates/` | `presets.ini.j2`, `radiance.yaml.j2` |

## Versioning & Release Policy

`llama-handler` follows [Semantic Versioning](https://semver.org/) managed via Commitizen (`.cz.toml` — see [CONTRIBUTING.md](../CONTRIBUTING.md)):

- **`0.x.y` (pre-1.0):** `0.MINOR.0` marks feature releases; `0.MINOR.PATCH` marks backwards-compatible bug fixes. See [CHANGELOG.md](../CHANGELOG.md).
- **`1.0.0+`:** once the CLI and `models-config.yaml` schema are declared stable, breaking changes require a major version bump.
- **Version parity & supply-chain verification:** CI verifies `.cz.toml == pyproject.toml == llama_handler.__version__` on every PR. Tagged releases (`vX.Y.Z`) pass a full Python compatibility matrix gate (`3.12`, `3.13`, `3.14`) before publishing wheels, sdists, source tarballs, Arch `.pkg.tar.zst` packages, CycloneDX SBOMs, and SLSA build provenance attestations (see [SECURITY.md](../SECURITY.md)).
