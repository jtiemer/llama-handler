# Compatibility

Platform, runtime, and AMD GPU hardware matrix for `llama-handler`.

## Platform & Runtime

| Platform | Runtime | Engines | Status |
|---|---|---|---|
| Linux (bare metal, Arch reference) | podman (rootless or rootful) | `llama-rocm`, `llama-vulkan`, `radiance` | **Supported** — preferred default |
| Linux (bare metal) | docker | `llama-rocm`, `llama-vulkan`, `radiance` | **Supported** — auto-detected fallback (`--runtime docker` / `LLAMA_HANDLER_RUNTIME=docker`); uses `--group-add` instead of podman's `--annotation` and rebuilds on `update` (Docker lacks `CreateCommand`) |
| Linux under WSL2 | podman / docker (inside WSL) | `llama-vulkan` | Experimental (`/dev/dri` via Dozen); ROCm/Radiance untested |
| macOS | podman machine / Docker Desktop | — | Not supported (no GPU passthrough into Linux VM) |

## AMD GPU Hardware Profiles

| Hardware | GFX Target | Profile | `llama-rocm` | `llama-vulkan` | `radiance` | Default Parallel |
|---|---|---|---|---|---|---|
| **AMD Radeon AI PRO R9700** (32 GiB VRAM) | `gfx1201` (RDNA4) | `r9700` | Supported | Supported | Supported (`libr4d`) | `4` |
| **AMD Ryzen AI Max / Strix Halo** (e.g. Minisforum MS-S1 Max / Strix Halo box, 96–128 GiB UMA) | `gfx1151` (RDNA 3.5) | `strix-halo` | Supported (unified-memory env vars) | Supported | Supported (`libhalo`, unified ledger) | `4` |
| Other AMD RDNA3 / RDNA4 GPUs | `gfx11xx` / `gfx12xx` | `generic` | Supported | Supported | Supported (`libr3d` / `libgeneric`) | `3` |

### Strix Halo (`gfx1151`) preparation notes

`llama-handler` auto-detects Strix Halo via KFD (`gfx_target_version` `110501` ->
`gfx1151`) or PCI ID (`1002:1586`) — or force it with `--hardware-profile strix-halo`
or `hardware.profile: strix-halo` in `models-config.yaml`.

What `llama-handler` adjusts automatically for Strix Halo:
- **Radiance**: Uses `gpu-headroom-mib: 4096` (Radiance also enforces at least
  `RAM / 8` on integrated GPUs), collapses `expert_tiered` placement to `vram`,
  omits host `prefix-cache-mib` (same RAM ledger), and relies on the bundled
  `libhalo` WMMA kernel library in `stilldeadcode/radiance`.
- **llama.cpp (`llama-rocm`)**: Strips discrete-VRAM `override-tensor` CPU
  offloads (which would copy RAM to RAM) and injects `HSA_ENABLE_SDMA=0`,
  `GPU_MAX_HEAP_SIZE=100`, `GPU_MAX_ALLOC_PERCENT=100`, and
  `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`.
- **Host kernel parameters recommended on Strix Halo Linux**:
  - Set `amdgpu.gttsize` / `ttm.pages_limit` (or BIOS UMA carve-out) so the GPU
    can allocate the desired share of system RAM (e.g. 96 GiB on a 128 GiB box).
  - Ensure your user belongs to the `render` and `video` groups.

## Security & Networking

- All engines default to **loopback only** (`127.0.0.1:8080`).
- `llama-rocm` and `llama-vulkan` publish `-p 127.0.0.1:<port>:8080` (`--lan`
  warns that llama-server has no API auth).
- `radiance` runs with `--network host` and binds `server.host: 127.0.0.1` by
  default so its keyless loopback admin routes (`/admin/fleet`, `/admin/reload`,
  `/admin/models/...`) work directly. With `--lan`, `RADIANCE_API_KEY` is
  required (passed via `-e RADIANCE_API_KEY`, never written to YAML or argv)
  unless `--allow-keyless-lan` is explicitly passed.
- Radiance seccomp defaults to `unconfined` (required for `io_uring` + NUMA
  syscalls); pass `--seccomp bundled` (or `radiance.seccomp: bundled` in YAML)
  to run confined with the bundled `seccomp-radiance.json`.
