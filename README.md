# llama-handler

[![CI](https://github.com/jtiemer/llama-handler/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jtiemer/llama-handler/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/jtiemer/llama-handler)](https://github.com/jtiemer/llama-handler/releases)
[![Python](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fjtiemer%2Fllama-handler%2Fmain%2Fpyproject.toml&query=%24.project.requires-python&label=Python&color=3776AB)](pyproject.toml)
[![Engines](https://img.shields.io/badge/Engines-llama.cpp%20%7C%20Radiance-blue)](#targets)
[![Runtime](https://img.shields.io/badge/Runtime-Podman%20%7C%20Docker-892CA0)](#install)
[![License](https://img.shields.io/github/license/jtiemer/llama-handler)](LICENSE)

Installable Python CLI (`uv` + PEP 517) for managing
**[llama.cpp](https://github.com/ggml-org/llama.cpp)** (ROCm / Vulkan) and
**[Radiance](https://codeberg.org/StillDeadcode/radiance)** containers on
**podman** (preferred) or **docker** — driven by one master YAML config with
idle-checked engine switching, desktop VRAM/RAM reserves, dynamic CPU
`performance` scaling, optional Caddy TLS reverse proxy (`llama-paddock`),
Hugging Face downloads, and Parquet performance metrics.

## Documentation

| Document | Contents |
| :--- | :--- |
| [docs/usage.md](docs/usage.md) | Complete CLI reference, global flags, env vars, `models-config.yaml` schema, and module architecture |
| [docs/compatibility.md](docs/compatibility.md) | Supported platforms, AMD GPU profiles (`r9700`, `strix-halo`, `generic`), one-time Linux host setup, and security |
| [docs/architecture/overview.md](docs/architecture/overview.md) | System flow diagram and Architecture Decision Records (ADR-001 through ADR-003) |
| [docs/reverse-proxy.md](docs/reverse-proxy.md) | Bundled Caddy TLS reverse proxy (`llama-handler reverse-proxy` on `llama-paddock`, Quadlet autostart, CA trust, `/v1/*` routing, verification) |
| [docs/metrics.md](docs/metrics.md) | Consolidated Parquet performance metrics, config snapshots, and DuckDB analysis queries |
| [docs/benchmark.md](docs/benchmark.md) | Opt-in `pi-agent` benchmark harness, RPC architecture, `--resume`, and windowed metrics |
| [docs/roadmap.md](docs/roadmap.md) | Shipped milestones and prioritized upcoming roadmap |
| [SECURITY.md](SECURITY.md) | Supported versions, SLSA provenance / CycloneDX SBOM verification, and vulnerability reporting |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Branching, Conventional Commits (Commitizen), pre-commit hooks, and release process |
| [CHANGELOG.md](CHANGELOG.md) | Version history (Keep a Changelog) |

## Install

Requires Python 3.10+, `podman` (preferred) or `docker`, and [`uv`](https://docs.astral.sh/uv/).

```sh
uv tool install --editable .                # core CLI -> ~/.local/bin/llama-handler
uv tool install --editable '.[metrics]'     # + pyarrow for `llama-handler metrics`
uv build                                    # wheel + sdist
```

Optional tools: `pyarrow` (`pacman -S python-pyarrow`) for `metrics`; `hf`
(`uv tool install huggingface_hub` / `pacman -S python-huggingface-hub`) for
`models add`. Arch Linux AUR recipe: [`packaging/aur/PKGBUILD`](packaging/aur/PKGBUILD)
(`llama-handler-git`); tagged releases attach wheel, sdist, source tarball,
`.pkg.tar.zst`, CycloneDX SBOM, and SLSA attestations.

**Recommended one-time Linux host setup** (for rootless Podman + AMD GPUs):
1. Add your user to the `render` and `video` groups (`/dev/kfd`, `/dev/dri`).
2. Raise `RLIMIT_MEMLOCK` to `unlimited` so Radiance pinned host pools never swap.
3. Grant `render` write access to `cpufreq` (or run `power-profiles-daemon`) for rootless automatic CPU `performance` switching while containers run.

Copy-pasteable commands and verification steps live in
[docs/compatibility.md#linux-host-setup](docs/compatibility.md#linux-host-setup).

## Quickstart

```sh
llama-handler completion install --rc        # Bash/Zsh/Fish tab-completion + guarded `lha` alias
llama-handler hardware                       # detected AMD GPU profile, memory & CPU scaling state
llama-handler config init                    # create models-config.yaml + VRAM/RAM reserve prompt
llama-handler config scan                    # discover cached GGUF / RAD / checkpoint models
llama-handler models add owner/repo          # detached background HF download into shared cache
lha use llama-rocm qwen4-35b-a3b-gguf        # start llama-rocm & load model (stops sibling if idle)
lha use radiance mistral-5-nano --parallel 4 # switch to Radiance (waits on TIME_WAIT, loads model)
lha status --json                            # containers, active engine, loaded models, active downloads
lha models                                   # list models on whichever engine is live
lha load 1                                   # load by index or exact model ID
lha parallel 4                               # adjust client parallelism (live on Radiance)
lha metrics                                  # incremental Parquet metrics -> ~/.config/llama-handler/metrics/
lha --version                                # Variant A release/commit provenance (ISO-8601 timestamp)
```

## Targets

| Target | Aliases | Engine | Container | GPU Devices |
| :--- | :--- | :--- | :--- | :--- |
| `llama-rocm` | `rocm` | llama.cpp (ROCm) | `llama-rocm` | `/dev/kfd`, `/dev/dri` |
| `llama-vulkan` | `vulkan` | llama.cpp (Vulkan) | `llama-vulkan` | `/dev/dri` |
| `radiance` | — | Radiance fleet (ROCm) | `radiance` | `/dev/kfd`, `/dev/dri` |

All engines default to **`127.0.0.1:8080`** so client URLs stay constant when
switching (or attach to `--network llama-paddock` behind the bundled Caddy TLS
reverse proxy — see [docs/reverse-proxy.md](docs/reverse-proxy.md)).
`use`/`start`/`create` inspect live in-flight requests on sibling containers
(stop if idle; refuse with warning if busy unless `--force`), wait cleanly for
lingering TCP `TIME_WAIT` sockets, and fail fast if a container exits during the
`/health` gate.

## How Config Generation Works

Edit one file: **`~/.config/llama-handler/models-config.yaml`** (skeleton:
[`examples/models-config.yaml`](examples/models-config.yaml)). From it,
`llama-handler` atomically renders (`0o644`) and mounts read-only:

- **`~/.cache/huggingface/presets.ini`** (`llama.cpp` presets) and
  **`~/.config/llama-handler/generated/llama-webui.json`** (optional Web UI config)
- **`~/.config/llama-handler/generated/radiance.yaml`** (`Radiance` fleet config;
  parent directory mounted `:ro` so live `reload` sees updates without restarts)

All containers run with `HF_HUB_OFFLINE=1` and read-only cache mounts so models
are downloaded exclusively via `hf` on the host. See
[docs/usage.md](docs/usage.md) for every CLI command, flag, and environment
variable, and [ADR-001](docs/architecture/001-master-config-and-offline-cache.md)
for the design rationale.
