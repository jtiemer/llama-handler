# llama-handler

An installable Python CLI (managed with [`uv`](https://docs.astral.sh/uv/)) for
running **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (ROCm / Vulkan)
and **[Radiance](https://codeberg.org/StillDeadcode/radiance)** inference
containers with podman — from a single master YAML config, with safe
idle-checked engine switching, client parallelism control, and built-in AMD
**Radeon AI PRO R9700** (`gfx1201`) and **Strix Halo** (`gfx1151`) hardware
profiles.

## Install

Requires Python 3.10+, [podman](https://podman.io), and [`uv`](https://docs.astral.sh/uv/).

```sh
# Install from this repo (editable, puts `llama-handler` on ~/.local/bin)
uv tool install --editable .

# Or build a wheel / sdist
uv build
```

On Arch Linux, an AUR recipe (`llama-handler-git`) is provided in
[`packaging/aur/PKGBUILD`](packaging/aur/PKGBUILD), and tagged releases attach
a pre-built `.pkg.tar.zst`, wheel, and source tarball.

## Quickstart

```sh
llama-handler hardware                # inspect detected AMD GPU profile
llama-handler config init             # create ~/.config/llama-handler/models-config.yaml
llama-handler config scan             # discover cached GGUF / RAD / HF models
llama-handler use llama-rocm          # start llama.cpp ROCm (stops other engine if idle)
llama-handler use radiance            # switch to Radiance fleet (stops llama.cpp if idle)
llama-handler status                  # containers, active engine, loaded/sleeping models
llama-handler models                  # list models on whichever engine is active
llama-handler load 1                  # load model #1 (index or exact id)
llama-handler parallel 4              # adjust client parallelism
llama-handler capabilities            # full generated CLI overview
```

## Targets

| Target | Aliases | Engine | Container | GPU Devices |
|---|---|---|---|---|
| `llama-rocm` | `rocm` | llama.cpp (ROCm) | `llama-rocm` | `/dev/kfd`, `/dev/dri` |
| `llama-vulkan` | `vulkan` | llama.cpp (Vulkan) | `llama-vulkan` | `/dev/dri` |
| `radiance` | — | Radiance fleet (ROCm) | `radiance` | `/dev/kfd`, `/dev/dri` |

All engines default to **`127.0.0.1:8080`** so client URLs stay unchanged when
switching. Switching (`use` / `start` / `create`) automatically checks whether
another managed container is serving in-flight requests: if idle it stops it
cleanly; if busy it prints a warning and refuses (override with `--force`).

## Master YAML & Config Generation

The master config lives at `~/.config/llama-handler/models-config.yaml` (repo
skeleton: [`examples/models-config.yaml`](examples/models-config.yaml)).

- **`presets.ini`** (`~/.cache/huggingface/presets.ini`) is rendered via Jinja2
  with a do-not-edit warning header. It is **not** overwritten if `presets.ini`
  is newer than `models-config.yaml` (unless `--force-render` or `--parallel`
  is explicitly given).
- **`radiance.yaml`** (`~/.config/llama-handler/generated/radiance.yaml`) is
  rendered via Jinja2 with `hf:<owner/repo>:<file>` snapshot paths resolved
  into `/models/...` and hardware-profile tuning applied.

## Commands

| Command | Description |
|---|---|
| `capabilities` / `caps` / `help-all` | Generated CLI overview; `capabilities <cmd>` shows that command's help |
| `hardware` / `hw` | Detected AMD GPU profile (`r9700`, `strix-halo`, `generic`) |
| `status` | All 3 containers, active engine, reachability, idle/busy state |
| `use` / `switch` `<target>` | One-command switch: stop other engine if idle, start or create target |
| `create <target>` | Create + start (`--replace`, `--parallel`, `--lan`, `--restart`, `--seccomp`, `--gpu`, `--extra`) |
| `start` / `stop` / `restart` / `remove` | Container lifecycle (idle-checked; `--force` overrides) |
| `logs <target> [--tail N] [-f]` | Tail container logs |
| `metrics [target] [--out DIR] [--full]` | Aggregate llama.cpp & Radiance logs into consolidated Parquet performance metrics |
| `update <target>` | Pull image, recreate (replays saved args unless `--reset-args`) |
| `models` / `list` / `ls` | List active models (`--json`, `--reload`), `--scan` HF cache, or `models add <owner/repo>` |
| `load` / `unload` / `reload [target]` | Model lifecycle across both llama.cpp and Radiance (`--park` on Radiance) |
| `parallel <N> [model]` | Live concurrency cap on Radiance, or re-render + reload `presets.ini` on llama.cpp |
| `config init\|memory\|render\|scan\|show` | Initialize, configure VRAM/RAM reserves, render Jinja2 configs, scan HF cache, inspect active config |

Global flags `--host`, `--port`, `--hf-cache`, `--preset-file`, `--config`,
`--hardware-profile`, `--runtime` work before **or after** the subcommand.

## Hardware Profiles

| Profile | Detection | Default Parallel | Notes |
|---|---|---|---|
| `r9700` | `gfx1201` / PCI `1002:7551` (32 GiB VRAM) | `4` | Discrete RDNA4; Radiance auto-loads `libr4d`, `gpu-headroom-mib: 2048` (2 GiB desktop reserve) |
| `strix-halo` | `gfx1151` / `gfx115x` / PCI `1002:1586` | `4` | Unified-memory APU; Radiance auto-loads `libhalo`, `placement: vram`, `gpu-headroom-mib: 4096`; strips CPU `override-tensor` and sets unified-memory ROCm env vars |
| `generic` | Fallback | `3` | Conservative defaults |

## Docs

- [docs/usage.md](docs/usage.md) — full command reference, config schema, and package architecture
- [docs/metrics.md](docs/metrics.md) — Parquet performance metrics schema, incremental pickup, config snapshots, and DuckDB queries
- [docs/compatibility.md](docs/compatibility.md) — platform, runtime, R9700, and Strix Halo matrix
- [docs/roadmap.md](docs/roadmap.md) — plan and status
- [docs/findings.md](docs/findings.md) — 2026-12-06 review findings archive (F1–F13)
