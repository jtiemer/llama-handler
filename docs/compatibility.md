# Compatibility

Platform, container runtime, AMD GPU profile, memory reserve, and security matrix.

## Platform & Runtime

| Platform | Runtime | Engines | Status |
|---|---|---|---|
| Linux (bare metal, Arch reference) | `podman` (rootless or rootful) | `llama-rocm`, `llama-vulkan`, `radiance` | **Supported** — preferred default |
| Linux (bare metal) | `docker` | `llama-rocm`, `llama-vulkan`, `radiance` | **Supported** — auto-detected fallback (`--runtime docker` / `LLAMA_HANDLER_RUNTIME=docker`); uses `--group-add` instead of podman's `--annotation` and rebuilds on `update` (Docker lacks `CreateCommand`) |
| Linux under WSL2 | `podman` / `docker` | `llama-vulkan` | Experimental (`/dev/dri` via Dozen); ROCm/Radiance untested |
| macOS | podman machine / Docker Desktop | — | Not supported (no AMD GPU passthrough into Linux VM) |

## Optional Extras & Host Dependencies

| Feature | Dependency | Install |
|---|---|---|
| Core CLI | Python ≥ 3.10, `PyYAML`, `Jinja2`, `podman` or `docker` | `uv tool install --editable .` / AUR `llama-handler-git` |
| `metrics` (Parquet export) | `pyarrow >= 17.0` | `uv pip install 'llama-handler[metrics]'` / `pacman -S python-pyarrow` |
| `models add` (HF downloads) | `hf` (or legacy `huggingface-cli`) | `uv tool install huggingface_hub` / `pacman -S python-huggingface-hub` |
| Hardware & CPU profiling | Linux `/sys/class/kfd`, `/sys/class/drm`, `/proc/meminfo`, `/proc/cpuinfo`, `cpufreq` | Built-in Linux sysfs/procfs (graceful fallback if absent) |

## AMD GPU Hardware Profiles

| Hardware | GFX Target | Profile | Engines | Default Parallel | Default VRAM Headroom |
|---|---|---|---|---|---|
| **AMD Radeon AI PRO R9700** (32 GiB VRAM) | `gfx1201` (RDNA4) | `r9700` | `llama-rocm`, `llama-vulkan`, `radiance` (`libr4d`) | `4` | `2048 MiB` (2 GiB desktop reserve) |
| **AMD Ryzen AI Max / Strix Halo** (96–128 GiB UMA) | `gfx1151` (RDNA 3.5) | `strix-halo` | `llama-rocm` (UMA env), `llama-vulkan`, `radiance` (`libhalo`) | `4` | `4096 MiB` (unified ledger) |
| Other AMD RDNA3 / RDNA4 GPUs | `gfx11xx` / `gfx12xx` | `generic` | `llama-rocm`, `llama-vulkan`, `radiance` (`libr3d`/`libgeneric`) | `3` | `2048 MiB` |

Default host RAM reserves across all profiles (configurable via first-run prompt or `llama-handler config memory`): **`16384 MiB`** kept free for OS/apps (`min_ram_free_mib`) and **`32768 MiB`** max container RAM (`max_llm_ram_mib`; `null`/`0` = unlimited), capped at `min(max_llm_ram_mib, host_ram - min_ram_free_mib)`.

### Strix Halo (`gfx1151`) Notes

Auto-detected via KFD (`gfx_target_version` `110501` → `gfx1151`) or PCI ID `1002:1586` (override with `--hardware-profile strix-halo` or `hardware.profile: strix-halo`).

- **Radiance**: `gpu-headroom-mib: 4096` (Radiance also floors at `RAM / 8` on iGPUs), collapses `expert_tiered` → `all_vram`, drops `prefix-cache-mib`, loads `libhalo`.
- **llama.cpp (`llama-rocm`)**: Strips discrete `override-tensor` CPU offloads and injects `HSA_ENABLE_SDMA=0`, `GPU_MAX_HEAP_SIZE=100`, `GPU_MAX_ALLOC_PERCENT=100`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`.
- **Host setup**: Configure `amdgpu.gttsize` / `ttm.pages_limit` (or BIOS UMA carve-out) for the desired GPU RAM share, and add your user to the `render` and `video` groups.

## Security & Networking

- **Loopback default (`127.0.0.1:8080`)**: `llama-*` publishes `-p 127.0.0.1:<port>:8080` (`--lan` warns llama-server has no auth). `radiance` uses `--network host` binding `127.0.0.1` so keyless loopback admin routes work directly; `--lan` requires `RADIANCE_API_KEY` (passed via `-e RADIANCE_API_KEY`, never in YAML or argv) unless `--allow-keyless-lan` is passed.
- **Seccomp**: `llama-vulkan` needs no relaxed seccomp; `llama-rocm` uses `seccomp=unconfined` + `--ipc=host` for `/dev/kfd`; `radiance` defaults to `unconfined` (`io_uring` + NUMA) with opt-in `--seccomp bundled` (`seccomp-radiance.json`) or custom JSON path.
- **Privacy in metrics**: Parquet rows omit `hostname`; config snapshots redact API keys/tokens and replace `$HOME` with `~`.
