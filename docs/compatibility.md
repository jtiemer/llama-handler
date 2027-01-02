# Compatibility

Platform, container runtime, AMD GPU profile, memory reserve, and security reference matrix.
For dependencies, installation, and one-time Linux host tuning, see [setup.md](setup.md).

## Platform & Runtime

| Platform | Runtime | Engines | Status |
|---|---|---|---|
| Linux (bare metal, Arch reference) | `podman` (rootless or rootful) | `llama-rocm`, `llama-vulkan`, `radiance` | **Supported** — preferred default; automatically uses Quadlet with user systemd, otherwise direct Podman |
| Linux (bare metal) | `docker` | `llama-rocm`, `llama-vulkan`, `radiance` | **Supported** — auto-detected fallback (`--runtime docker` / `LLAMA_HANDLER_RUNTIME=docker`); uses ordinary Docker containers, `--group-add` instead of podman's `--annotation`, and rebuilds on `update` (Docker lacks `CreateCommand`) |
| Linux under WSL2 | `podman` / `docker` | `llama-vulkan` | Experimental (`/dev/dri` via Dozen); ROCm/Radiance untested |
| macOS | podman machine / Docker Desktop | — | Not supported (no AMD GPU passthrough into Linux VM) |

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
- **Host setup**: Configure `amdgpu.gttsize` / `ttm.pages_limit` (or BIOS UMA carve-out) and apply the one-time Linux host setup in [setup.md#one-time-linux-host-setup](setup.md#one-time-linux-host-setup).

## Security & Networking

- **Loopback default (`127.0.0.1:8080`)**: `llama-*` publishes `-p 127.0.0.1:<port>:8080` (`--lan` warns llama-server has no auth). By default, `radiance` uses `--network host` binding `127.0.0.1` so keyless loopback admin routes work directly; `--lan` requires `RADIANCE_API_KEY` (passed via `-e RADIANCE_API_KEY`, never in YAML or argv) unless `--allow-keyless-lan` is passed.
- **Caddy TLS reverse proxy (`--network llama-paddock`)**: For LAN/VPN HTTPS access, set `network: llama-paddock` in `models-config.yaml` and run the bundled Caddy reverse proxy (`llama-handler reverse-proxy`, [docs/reverse-proxy.md](reverse-proxy.md), [ADR-002](architecture/002-tls-proxy-and-network-isolation.md)). Backends remain bound strictly to `127.0.0.1:8080`, remote calls require Bearer authentication over TLS, `/radiance/admin/*` and `/radiance/diagnostics*` are blocked with `403`, and stopped backends fail fast with HTTP `503`.
- **Seccomp**: `llama-vulkan` needs no relaxed seccomp; `llama-rocm` uses `seccomp=unconfined` + `--ipc=host` for `/dev/kfd`; `radiance` defaults to `unconfined` (`io_uring` + NUMA) with opt-in `--seccomp bundled` (`seccomp-radiance.json`) or custom JSON path.
- **Supply chain & privacy**: Release artifacts carry SLSA provenance and CycloneDX SBOM attestations ([SECURITY.md](../SECURITY.md)). Parquet metrics omit `hostname`, redact API keys/tokens, and replace `$HOME` with `~`.
