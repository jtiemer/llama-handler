# ADR-003: Hardware Profiles, Memory Reserves & Rootless Host Tuning (`RLIMIT_MEMLOCK` + CPU EPP)

- **Status**: Implemented ([#29](https://github.com/jtiemer/llama-handler/issues/29), [#86](https://github.com/jtiemer/llama-handler/issues/86), [#87](https://github.com/jtiemer/llama-handler/issues/87), [#100](https://github.com/jtiemer/llama-handler/issues/100), [#102](https://github.com/jtiemer/llama-handler/issues/102))
- **Date**: 2026-12-25

---

## Context

AMD Linux workstations span two very different memory topologies — discrete GPUs with separate VRAM + host RAM (e.g.
Radeon AI PRO R9700, 32 GiB VRAM + 64 GiB RAM) and unified-memory APUs (e.g. Strix Halo `gfx1151`, 96–128 GiB UMA) —
and run rootless containers on interactive desktop systems where:

1. Unbounded LLM allocations can OOM-kill the desktop compositor or trigger heavy swap thrashing.
2. Rootless Podman inherits the user session's default `RLIMIT_MEMLOCK` (often `8 MiB` on Arch Linux), silently
   preventing Radiance from `mlock`ing host-tiered MoE expert pools (e.g. Mistral 5 Nano 95B-A7B, Qwen4 35B-A3B).
3. Default laptop/desktop CPU power profiles (`balance_performance` / `powersave`) add scheduling latency to MoE
   host-expert transfers and speculative draft loops, while permanently pinning CPUs to `performance` wastes idle power.

## Decision

1. **Sysfs-driven hardware profiles (`r9700`, `strix-halo`, `generic`)**:
   - `hardware.py` reads Linux `/sys/class/kfd`, `/sys/class/drm`, and `/proc/meminfo` (no `rocm-smi` dependency,
     graceful fallback when sysfs is absent).
   - Discrete `r9700` (`gfx1201`, PCI `1002:7551`) defaults to `parallel=4`, `min_vram_free_mib=2048`, Radiance
     `libr4d`, and llama.cpp `fit-target` + `--models-memory-margin`.
   - Unified-memory `strix-halo` (`gfx1151`, PCI `1002:1586`) defaults to `parallel=4`, `min_vram_free_mib=4096`,
     strips discrete `override-tensor` CPU offloads, injects ROCm UMA env vars, collapses Radiance `expert_tiered` →
     `all_vram` (normalizing legacy `vram` → `all_vram`), and selects `libhalo`.
2. **Unified desktop VRAM & host RAM reserves**:
   - Three knobs under `hardware:` (`min_vram_free_mib`, `min_ram_free_mib`, `max_llm_ram_mib`) translate consistently
     into Radiance (`gpu-headroom-mib`, `host-headroom-mib`, `host-mib`), llama.cpp (`fit-target`,
     `--models-memory-margin`), and container `--memory` caps (`min(max_llm_ram_mib, host_ram - min_ram_free_mib)`).
   - For Radiance models declaring `host-pool-mib`, `config.py` warns when `host-pool-mib` exceeds configured host RAM
     and raises the container cgroup `--memory` cap to at least `radiance.memory.host-mib` so explicit pools are not
     silently OOM-killed.
3. **One-time rootless `RLIMIT_MEMLOCK=unlimited` host setup**:
   - `llama-handler` passes `--ulimit memlock=-1` to Radiance, and documents the one-time PAM/systemd user limit
     configuration ([`docs/setup.md#one-time-linux-host-setup`](../setup.md#one-time-linux-host-setup)) so rootless
     Podman can honor it.
4. **Dynamic, rootless CPU `performance` switching (`cpu_power.py`)**:
   - Controlled by `hardware.cpu_performance_mode: auto | on | off` (default `auto`).
   - On container `start`/`create`/`use`, switches CPU scaling to `performance` via the first available rootless
     backend: `powerprofilesctl` → `tuned-adm` → writable sysfs (`energy_performance_preference` / `scaling_governor`,
     enabled via one-time `systemd-tmpfiles` `render` group rule).
   - Persists the prior state in `~/.config/llama-handler/cpu-power-state.json` and restores it only when **zero**
     managed containers remain running — avoiding unnecessary flapping during engine switches.

## Consequences

- **Positive**: One `models-config.yaml` works across discrete RDNA4 and unified Strix Halo machines; pinned Radiance
  expert pools avoid NVMe swap stalls; CPU stays power-efficient at idle and ramps automatically during inference.
- **Trade-off**: Achieving zero-`sudo` `RLIMIT_MEMLOCK` and sysfs EPP control requires a one-time root host setup step
  documented in [docs/setup.md#one-time-linux-host-setup](../setup.md#one-time-linux-host-setup).
