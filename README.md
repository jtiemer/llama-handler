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
idle-checked engine switching, desktop VRAM/RAM reserves, client parallelism
control, Hugging Face downloads, and Parquet performance metrics.

## Install

Requires Python 3.10+, `podman` (or `docker`), and [`uv`](https://docs.astral.sh/uv/).

```sh
uv tool install --editable .                # core CLI -> ~/.local/bin/llama-handler
uv tool install --editable '.[metrics]'     # + pyarrow for `llama-handler metrics`
uv build                                    # wheel + sdist
```

Optional tools: `pyarrow` (`pacman -S python-pyarrow`) for `metrics`; `hf`
(`uv tool install huggingface_hub` / `pacman -S python-huggingface-hub`) for
`models add`. Arch Linux AUR recipe: [`packaging/aur/PKGBUILD`](packaging/aur/PKGBUILD)
(`llama-handler-git`); tagged releases attach wheel, sdist, source tarball, and
`.pkg.tar.zst`.

### Recommended Linux Host Setup (One-Time)

For rootless `podman` with AMD GPUs, Radiance pinned host pools (e.g. Qwen4 / Mistral 5 Nano),
and automatic CPU `performance` switching while containers run:

1. **GPU device groups**: ensure your user is in `render` and `video` (`sudo usermod -aG render,video "$USER"`).
2. **Unlimited `RLIMIT_MEMLOCK`** (prevents Radiance's pinned host pools from swapping under rootless Podman's default `8 MiB` cap):
   ```sh
   sudo install -d -m 755 /etc/security/limits.d /etc/systemd/user.conf.d
   printf '%s soft memlock unlimited\n%s hard memlock unlimited\n' "$USER" "$USER" | sudo tee /etc/security/limits.d/99-llama-memlock.conf
   printf '[Manager]\nDefaultLimitMEMLOCK=infinity\n' | sudo tee /etc/systemd/user.conf.d/99-memlock.conf
   ```
   *(Applies after logging out/in or rebooting; verify with `ulimit -l` → `unlimited`.)*
3. **Rootless dynamic CPU governor/EPP switching** (lets `llama-handler` switch to `performance` on container `start` and restore `balance_performance`/`powersave` on `stop` without `sudo` — either install `power-profiles-daemon` or grant `render` group write access):
   ```sh
   printf 'z /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference 0664 root render -\nz /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 0664 root render -\n' | sudo tee /etc/tmpfiles.d/99-cpufreq-render.conf
   sudo systemd-tmpfiles --create /etc/tmpfiles.d/99-cpufreq-render.conf
   ```

See [`docs/compatibility.md#linux-host-setup`](docs/compatibility.md#linux-host-setup) for full details and verification steps.

## Quickstart

```sh
llama-handler completion install             # install Bash/Zsh/Fish tab-completion + guarded `lha` alias
llama-handler hardware                       # detected AMD GPU profile & defaults
llama-handler config init                    # create models-config.yaml + VRAM/RAM reserve prompt
llama-handler config scan                    # discover cached GGUF / RAD / checkpoint models
llama-handler models add owner/repo          # background HF download into shared cache
lha use llama-rocm qwen4-35b-a3b-gguf        # start llama-rocm & load model (stops sibling if idle)
lha use radiance --parallel 4                # switch to Radiance (waits on TIME_WAIT)
lha status --json                            # containers, active engine, loaded/sleeping models
lha models                                   # list models on whichever engine is live
lha load 1                                   # load by index or exact model ID
lha parallel 4                               # adjust client parallelism (live on Radiance)
lha metrics                                  # incremental Parquet metrics -> ~/.config/llama-handler/metrics/
lha --version                                # release/commit provenance (hash, +N commits, --dirty, date)
```

## Targets

| Target | Aliases | Engine | Container | GPU Devices |
|---|---|---|---|---|
| `llama-rocm` | `rocm` | llama.cpp (ROCm) | `llama-rocm` | `/dev/kfd`, `/dev/dri` |
| `llama-vulkan` | `vulkan` | llama.cpp (Vulkan) | `llama-vulkan` | `/dev/dri` |
| `radiance` | — | Radiance fleet (ROCm) | `radiance` | `/dev/kfd`, `/dev/dri` |

All engines default to **`127.0.0.1:8080`** so client URLs stay constant when
switching. `use`/`start`/`create` inspect live in-flight requests on sibling
containers (stop if idle; refuse with warning if busy unless `--force`), wait
cleanly for lingering TCP `TIME_WAIT` sockets to clear, and fail fast if a
container exits during the `/health` gate (`30s` llama / `45s` radiance;
override with `--health-timeout`).

## Config, Memory Reserves & Generation

Master config: `~/.config/llama-handler/models-config.yaml` (skeleton:
[`examples/models-config.yaml`](examples/models-config.yaml)).

- **First-run memory reserve setup**: On first interactive TTY invocation (or
  `config init` / `config memory`), prompts once for desktop VRAM headroom
  (default `2 GiB`), host RAM kept free for OS/apps (default `16 GiB`), and max
  container RAM (default `32 GiB`, `0` = unlimited). Enforced across Radiance
  (`gpu-headroom-mib`, `host-headroom-mib`, `host-mib`), llama.cpp
  (`fit-target`, `--models-memory-margin`), and container `--memory`.
- **`presets.ini`** (`~/.cache/huggingface/presets.ini`): Jinja2-rendered with
  do-not-edit banner; resolves `hf-repo` entries strictly to cached local files
  under `/root/.cache/huggingface/hub/...` (omitting uncached models so
  `llama-server` never downloads weights internally). Skipped if newer than
  `models-config.yaml` unless `--force-render` or `--parallel` is passed.
- **`radiance.yaml`** (`~/.config/llama-handler/generated/radiance.yaml`):
  Jinja2-rendered with `hf:<owner/repo>[:file]` snapshot paths resolved strictly
  to `/models/...` (omitting uncached models rather than falling back to raw
  repo IDs) and hardware-profile overrides applied.
- **HF-only model downloads**: All models live in `<hf_cache>/hub` and are
  downloaded exclusively via the `hf` CLI. If a configured model is missing when
  running `use`/`start`/`create`/`load`, `llama-handler` warns, offers a
  background `hf` download (updating `radiance.yaml` and `presets.ini`
  automatically once complete), and offers starting an alternative cached
  model/engine while the download runs.

## Commands

| Command | Summary |
|---|---|
| `capabilities` (`caps`, `help-all`) `[cmd]` `[--json]` | Generated CLI overview (or JSON) or full help for one command |
| `hardware` (`hw`) `[--json]` | Detected AMD GPU profile (`r9700`, `strix-halo`, `generic`) |
| `status` `[--json]` | Container states, published ports, active engine, isolated Web UI URL, loaded/sleeping models, busy/idle, and active background HF downloads |
| `open` (`ui`) `[--print]` | Open active engine's Web UI on an isolated loopback origin (`127.0.0.1` llama vs `localhost` Radiance) |
| `use` (`switch`) `<target> [model]` | Switch engine: handle missing models, stop idle sibling, create/start target, wait for `/health`, optionally load `[model]` (`--dry-run`) |
| `create <target> [model]` | Create + start (`--replace`, `--parallel`, `--gpu/--device`, `--lan`, `--restart`, `--memory-margin`, `--max-ram-gb`, `--no-webui`, `--health-timeout`, `--seccomp`, `--extra`, `--download-missing`, `--no-download`, `--dry-run`) |
| `start` / `stop` / `restart` / `remove` (`rm`) | Container lifecycle (idle-checked; `--force`, `--dry-run`; optional `[model]` on `start`/`restart`; `start --no-create`) |
| `logs <target> [--tail N] [-f]` | Tail or follow container logs |
| `metrics [target] [--out DIR] [--full] [--json]` | Consolidated incremental (or `--full`) Parquet metrics + content-addressed config snapshots |
| `update <target> [--image REF] [--start\|--no-start] [--reset-args] [--dry-run]` | Pull image + latest version tag and update container preserving prior state (running/stopped/not-created; idle-checked; replays saved podman args unless `--reset-args`) |
| `models` (`list`, `ls`) | List active models (`--json`, `--reload`), `--scan` HF cache, or `models add <owner/repo> [--include] [--revision]` |
| `load` / `unload` / `reload [target]` | Model lifecycle across llama.cpp & Radiance (`unload --park` parks in RAM on Radiance) |
| `parallel <N> [model]` | Live `max-in-flight` on Radiance, or re-render + reload `presets.ini` on llama.cpp |
| `config init\|memory\|render\|import-webui\|scan\|show` | Init skeleton, tune VRAM/RAM reserves, render configs (warn-and-omit uncached models; `--download-missing`), import llama Web UI JSON, scan HF cache, show resolved config (`--json`) |
| `completion bash\|zsh\|fish\|install` | Dynamic context-aware tab-completion (engine-filtered models, live-probed hardware) and collision-safe `lha` shell alias |
| `help [cmd [subcmd]]` | Show top-level grouped help or detailed help for any command/subcommand |
| `version [--json]` | Show version and git commit provenance (same as `--version`, or JSON) |

Global flags usable **before or after** any subcommand: `--host`, `--port`,
`--hf-cache`, `--preset-file`, `--config`, `--hardware-profile`, `--runtime`.
`--version` prints version + git commit provenance (e.g. `llama-handler 0.2.1 (964d15d 2026-12-14)`
on releases, or `llama-handler 0.2.1 (347fdd9 +3 commits --dirty 2026-12-21)` on dev builds).
Honors `NO_COLOR` / `FORCE_COLOR`, provides "Did you mean …?" typo suggestions, and ships
`docs/man/llama-handler.1` (`man llama-handler`).

## Hardware Profiles

| Profile | Detection | Default Parallel | VRAM Headroom | Key Auto-Tuning |
|---|---|---|---|---|
| `r9700` | `gfx1201` / PCI `1002:7551` (32 GiB) | `4` | `2048 MiB` | Discrete RDNA4; Radiance `libr4d`, llama `fit-target` + `--models-memory-margin` |
| `strix-halo` | `gfx1151` / PCI `1002:1586` (UMA) | `4` | `4096 MiB` | Unified memory; strips CPU `override-tensor`, sets ROCm UMA env vars, Radiance `libhalo` + `placement: all_vram` |
| `generic` | Fallback | `3` | `2048 MiB` | Conservative discrete defaults |

## Docs

- [docs/usage.md](docs/usage.md) — full command flags, environment variables, config schema, and module layout
- [docs/metrics.md](docs/metrics.md) — Parquet schema, incremental pickup, config snapshots, and DuckDB queries
- [docs/benchmark.md](docs/benchmark.md) — opt-in pi-agent benchmark harness, CLI flags, RPC architecture, and windowed metrics
- [CHANGELOG.md](CHANGELOG.md) — release history and version changes
- [docs/compatibility.md](docs/compatibility.md) — platform, runtime, hardware profiles, memory reserves, and security
- [docs/roadmap.md](docs/roadmap.md) — current status, planned work, and shipped milestones
