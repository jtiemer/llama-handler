"""Hardware detection and AMD GPU profiles (Radeon AI PRO R9700, Strix Halo, generic)."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MIN_VRAM_FREE_MIB = 2048  # 2 GiB desktop VRAM reserve on discrete GPUs
DEFAULT_MIN_RAM_FREE_MIB = 16384  # 16 GiB host RAM reserve for OS & apps
DEFAULT_MAX_LLM_RAM_MIB = 32768  # 32 GiB default max host RAM for containers / LLMs


@dataclass(frozen=True)
class MemoryReserves:
    """Configured VRAM headroom and host RAM reserves/caps (in MiB)."""

    min_vram_free_mib: int = DEFAULT_MIN_VRAM_FREE_MIB
    min_ram_free_mib: int = DEFAULT_MIN_RAM_FREE_MIB
    max_llm_ram_mib: int | None = DEFAULT_MAX_LLM_RAM_MIB

    def effective_container_ram_mib(self, host_ram_mib: int | None) -> int | None:
        """Compute effective container RAM cap respecting both `max_llm_ram_mib` and `min_ram_free_mib`."""
        limit = self.max_llm_ram_mib if (self.max_llm_ram_mib and self.max_llm_ram_mib > 0) else None
        if host_ram_mib is not None and self.min_ram_free_mib > 0:
            avail = host_ram_mib - self.min_ram_free_mib
            if avail >= 1024:
                limit = avail if limit is None else min(limit, avail)
        return limit


@dataclass(frozen=True)
class CpuInfo:
    """Detected host CPU identity and frequency-scaling state (no hostname)."""

    model: str | None
    cores: int | None
    threads: int | None
    governor: str | None
    epp: str | None


@dataclass(frozen=True)
class HardwareProfile:
    """Detected or configured AMD GPU hardware profile and tuning defaults."""

    name: str  # "r9700" | "strix-halo" | "generic"
    label: str
    gfx_target: str | None  # e.g. "gfx1201", "gfx1151"
    unified_memory: bool
    vram_mib: int | None
    ram_mib: int | None
    default_parallel: int  # default client concurrency (llama parallel / radiance max-num-seqs)
    radiance_gpu_headroom_mib: int
    radiance_placement: str  # "auto" | "all_vram" | "expert_tiered"
    radiance_prefix_cache_mib: int | None  # None = let radiance auto / 0 on unified
    radiance_kernels: str | None
    llama_extra_env: dict[str, str]
    notes: tuple[str, ...] = ()


# Known hardware profiles (can also be explicitly chosen in models-config.yaml
# via `hardware.profile: r9700 | strix-halo | generic | auto`).
PROFILES: dict[str, HardwareProfile] = {
    "r9700": HardwareProfile(
        name="r9700",
        label="AMD Radeon AI PRO R9700 (RDNA4, gfx1201, 32 GiB VRAM)",
        gfx_target="gfx1201",
        unified_memory=False,
        vram_mib=32768,
        ram_mib=None,
        # On 32 GiB discrete VRAM with 27B–35B Q4/IQ4R models + q8/i8 KV cache,
        # 4 concurrent client slots hit the sweet spot before KV pressure or
        # recurrent state squeezes long-context sessions.
        default_parallel=4,
        radiance_gpu_headroom_mib=2048,
        radiance_placement="auto",
        radiance_prefix_cache_mib=2048,
        radiance_kernels=None,  # libr4d auto-selected for gfx1201
        llama_extra_env={},
        notes=(
            "Discrete 32 GiB RDNA4 card; Radiance uses libr4d automatically.",
            "For Qwen4-35B-A3B on 32 GiB VRAM, keep PLE/n-gram table in host RAM "
            "(override-tensor / auto placement).",
        ),
    ),
    "strix-halo": HardwareProfile(
        name="strix-halo",
        label="AMD Ryzen AI Max / Strix Halo (RDNA 3.5, gfx1151, Unified Memory APU)",
        gfx_target="gfx1151",
        unified_memory=True,
        vram_mib=None,
        ram_mib=None,
        # Strix Halo has up to 96–128 GiB unified RAM (memory-bandwidth bound
        # rather than capacity bound): 4 concurrent streams saturate memory
        # bandwidth well without blowing up TTFT.
        default_parallel=4,
        # Radiance reserves max(gpu-headroom-mib, RAM/8) on integrated GPUs;
        # keep a sensible floor so the OS never starves under unified memory.
        radiance_gpu_headroom_mib=4096,
        radiance_placement="all_vram",
        # On unified memory, host RAM *is* GPU memory: Radiance collapses the
        # host prefix-cache tier to 0 automatically, so don't double-charge RAM.
        radiance_prefix_cache_mib=None,
        radiance_kernels=None,  # libhalo auto-selected for gfx1151
        llama_extra_env={
            # Required by ROCm/HIP on Strix Halo unified-memory APUs so
            # llama.cpp ROCm allocates across GTT/unified system memory cleanly
            # and avoids SDMA stalls on gfx1151.
            "HSA_ENABLE_SDMA": "0",
            "GPU_MAX_HEAP_SIZE": "100",
            "GPU_MAX_ALLOC_PERCENT": "100",
            "GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1",
        },
        notes=(
            "Unified-memory APU (gfx1151): Radiance loads libhalo and charges "
            "GPU + pinned host pools to one RAM ledger.",
            "For llama.cpp on Strix Halo, Vulkan (`llama-vulkan`) or ROCm with unified memory "
            "/ GTT kernel params (amdgpu.gttsize / ttm.pages_limit) are supported.",
            "Do not offload tensors to CPU on unified memory "
            "(`override-tensor` / `expert_tiered` host pools copy RAM to RAM).",
        ),
    ),
    "generic": HardwareProfile(
        name="generic",
        label="Generic AMD GPU",
        gfx_target=None,
        unified_memory=False,
        vram_mib=None,
        ram_mib=None,
        default_parallel=3,
        radiance_gpu_headroom_mib=2048,
        radiance_placement="auto",
        radiance_prefix_cache_mib=1024,
        radiance_kernels=None,
        llama_extra_env={},
        notes=(),
    ),
}


def decode_kfd_gfx_version(raw: int) -> str | None:
    """Convert KFD `gfx_target_version` integer (e.g. 120001, 110501) to `gfxXXXX`."""
    if raw <= 0:
        return None
    major = raw // 10000
    minor = (raw // 100) % 100
    stepping = raw % 100
    return f"gfx{major}{minor}{stepping}"


def _read_kfd_gfx_targets(kfd_root: Path = Path("/sys/class/kfd/kfd/topology/nodes")) -> list[str]:
    targets: list[str] = []
    if not kfd_root.is_dir():
        return targets
    for props in sorted(kfd_root.glob("*/properties")):
        try:
            text = props.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("gfx_target_version "):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    gfx = decode_kfd_gfx_version(int(parts[1]))
                    if gfx:
                        targets.append(gfx)
    return targets


def _read_drm_pci_and_vram(drm_root: Path = Path("/sys/class/drm")) -> tuple[list[str], int | None]:
    pci_ids: list[str] = []
    vram_mib: int | None = None
    if not drm_root.is_dir():
        return pci_ids, vram_mib
    for card in sorted(drm_root.glob("card[0-9]*")):
        dev = card / "device"
        uevent = dev / "uevent"
        if uevent.is_file():
            try:
                for line in uevent.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("PCI_ID="):
                        pci_ids.append(line.split("=", 1)[1].strip().upper())
            except OSError:
                pass
        vram_file = dev / "mem_info_vram_total"
        if vram_file.is_file():
            try:
                vram_bytes = int(vram_file.read_text(encoding="utf-8").strip())
                mib = vram_bytes // (1024 * 1024)
                if vram_mib is None or mib > vram_mib:
                    vram_mib = mib
            except (OSError, ValueError):
                pass
    return pci_ids, vram_mib


def _read_ram_mib(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) // 1024
    except OSError:
        return None
    return None


def detect_hardware(
    profile_override: str | None = None,
    *,
    kfd_root: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    drm_root: Path = Path("/sys/class/drm"),
    meminfo: Path = Path("/proc/meminfo"),
) -> HardwareProfile:
    """Detect local AMD GPU hardware or resolve an explicit profile override.

    Recognition rules (when `profile_override` is None or `"auto"`):
      - `gfx1151` / `gfx115x` (or Strix Halo PCI IDs `1002:1586`) -> `strix-halo`
      - `gfx1201` with PCI ID `1002:7551` (or >= 30 GiB VRAM) -> `r9700`
      - otherwise -> `generic`
    """
    gfx_targets = _read_kfd_gfx_targets(kfd_root)
    pci_ids, vram_mib = _read_drm_pci_and_vram(drm_root)
    ram_mib = _read_ram_mib(meminfo)

    if profile_override and profile_override != "auto":
        base = PROFILES.get(profile_override)
        if base is None:
            valid = ", ".join(["auto", *sorted(PROFILES.keys())])
            raise ValueError(f"unknown hardware profile '{profile_override}' (expected one of: {valid})")
        return HardwareProfile(
            name=base.name,
            label=base.label,
            gfx_target=gfx_targets[0] if gfx_targets else base.gfx_target,
            unified_memory=base.unified_memory,
            vram_mib=vram_mib if vram_mib is not None else base.vram_mib,
            ram_mib=ram_mib,
            default_parallel=base.default_parallel,
            radiance_gpu_headroom_mib=base.radiance_gpu_headroom_mib,
            radiance_placement=base.radiance_placement,
            radiance_prefix_cache_mib=base.radiance_prefix_cache_mib,
            radiance_kernels=base.radiance_kernels,
            llama_extra_env=dict(base.llama_extra_env),
            notes=base.notes,
        )

    # Auto-detect: prefer discrete R9700 if present alongside an iGPU, else Strix Halo.
    is_r9700 = "1002:7551" in pci_ids or ("gfx1201" in gfx_targets and (vram_mib or 0) >= 30000)
    is_strix_halo = any(g.startswith("gfx115") for g in gfx_targets) or "1002:1586" in pci_ids

    if is_r9700:
        base = PROFILES["r9700"]
        primary_gfx = "gfx1201"
    elif is_strix_halo:
        base = PROFILES["strix-halo"]
        primary_gfx = next((g for g in gfx_targets if g.startswith("gfx115")), "gfx1151")
    else:
        base = PROFILES["generic"]
        primary_gfx = gfx_targets[0] if gfx_targets else None

    return HardwareProfile(
        name=base.name,
        label=base.label,
        gfx_target=primary_gfx,
        unified_memory=base.unified_memory,
        vram_mib=vram_mib if vram_mib is not None else base.vram_mib,
        ram_mib=ram_mib,
        default_parallel=base.default_parallel,
        radiance_gpu_headroom_mib=base.radiance_gpu_headroom_mib,
        radiance_placement=base.radiance_placement,
        radiance_prefix_cache_mib=base.radiance_prefix_cache_mib,
        radiance_kernels=base.radiance_kernels,
        llama_extra_env=dict(base.llama_extra_env),
        notes=base.notes,
    )


def detect_cpu_info(
    *,
    cpuinfo: Path = Path("/proc/cpuinfo"),
    cpufreq_root: Path = Path("/sys/devices/system/cpu/cpu0/cpufreq"),
) -> CpuInfo:
    """Detect host CPU model, physical/logical core counts, and cpufreq governor/EPP."""
    model: str | None = None
    threads = 0
    physical_core_pairs: set[tuple[str, str]] = set()
    reported_cores: int | None = None

    if cpuinfo.is_file():
        try:
            text = cpuinfo.read_text(encoding="utf-8", errors="replace")
            cur_phys: str | None = None
            cur_core: str | None = None
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if not line:
                    if cur_phys is not None and cur_core is not None:
                        physical_core_pairs.add((cur_phys, cur_core))
                    cur_phys = None
                    cur_core = None
                    continue
                if ":" not in line:
                    continue
                key, val = (p.strip() for p in line.split(":", 1))
                if key == "processor":
                    threads += 1
                elif key in {"model name", "Hardware"} and model is None and val:
                    model = val
                elif key == "physical id":
                    cur_phys = val
                elif key == "core id":
                    cur_core = val
                elif key == "cpu cores" and reported_cores is None and val.isdigit():
                    reported_cores = int(val)
            if cur_phys is not None and cur_core is not None:
                physical_core_pairs.add((cur_phys, cur_core))
        except OSError:
            pass

    effective_threads = threads if threads > 0 else os.cpu_count()
    effective_cores = len(physical_core_pairs) if physical_core_pairs else reported_cores

    governor: str | None = None
    epp: str | None = None
    gov_path = cpufreq_root / "scaling_governor"
    if gov_path.is_file():
        with contextlib.suppress(OSError):
            governor = gov_path.read_text(encoding="utf-8", errors="replace").strip() or None
    epp_path = cpufreq_root / "energy_performance_preference"
    if epp_path.is_file():
        with contextlib.suppress(OSError):
            epp = epp_path.read_text(encoding="utf-8", errors="replace").strip() or None

    return CpuInfo(
        model=model,
        cores=effective_cores,
        threads=effective_threads,
        governor=governor,
        epp=epp,
    )


def cpu_info_as_dict(cpu: CpuInfo) -> dict[str, Any]:
    return {
        "model": cpu.model,
        "cores": cpu.cores,
        "threads": cpu.threads,
        "governor": cpu.governor,
        "epp": cpu.epp,
    }


def profile_as_dict(hw: HardwareProfile) -> dict[str, Any]:
    return {
        "name": hw.name,
        "label": hw.label,
        "gfx_target": hw.gfx_target,
        "unified_memory": hw.unified_memory,
        "vram_mib": hw.vram_mib,
        "ram_mib": hw.ram_mib,
        "default_parallel": hw.default_parallel,
        "radiance_gpu_headroom_mib": hw.radiance_gpu_headroom_mib,
        "radiance_placement": hw.radiance_placement,
    }


@dataclass(frozen=True)
class DetectedDevice:
    """One local compute device probed from Linux sysfs (fast, no GPU init)."""

    selector: str  # "0", "1", "apu", "cpu"
    kind: str  # "gpu" | "apu" | "cpu"
    label: str
    gfx_target: str | None = None
    pci_id: str | None = None
    vram_mib: int | None = None


def probe_local_devices(
    *,
    kfd_root: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    drm_root: Path = Path("/sys/class/drm"),
) -> list[DetectedDevice]:
    """Fast sysfs-only probe returning compute devices actually present on this host."""
    devices: list[DetectedDevice] = []
    gfx_targets = _read_kfd_gfx_targets(kfd_root)
    pci_ids, _ = _read_drm_pci_and_vram(drm_root)

    # Enumerate DRM render nodes (`renderD128`, `renderD129`, ...) or card nodes.
    render_nodes: list[Path] = []
    if drm_root.is_dir():
        render_nodes = sorted(drm_root.glob("renderD[0-9]*"))

    gpu_count = max(len(render_nodes), len(gfx_targets))
    for idx in range(gpu_count):
        gfx = gfx_targets[idx] if idx < len(gfx_targets) else None
        pci = pci_ids[idx] if idx < len(pci_ids) else None
        desc_parts = [p for p in (gfx, pci) if p]
        label = f"GPU {idx}" + (f" ({', '.join(desc_parts)})" if desc_parts else "")
        devices.append(
            DetectedDevice(
                selector=str(idx),
                kind="gpu",
                label=label,
                gfx_target=gfx,
                pci_id=pci,
            )
        )

    is_apu = any(g.startswith("gfx115") for g in gfx_targets) or "1002:1586" in pci_ids
    if is_apu:
        devices.append(
            DetectedDevice(
                selector="apu",
                kind="apu",
                label="AMD Ryzen AI Max / Strix Halo unified-memory APU",
                gfx_target=next((g for g in gfx_targets if g.startswith("gfx115")), "gfx1151"),
            )
        )

    devices.append(DetectedDevice(selector="cpu", kind="cpu", label="Host CPU only"))
    return devices


def available_hardware_profiles(
    *,
    kfd_root: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    drm_root: Path = Path("/sys/class/drm"),
    meminfo: Path = Path("/proc/meminfo"),
) -> list[str]:
    """Return `--hardware-profile` values valid for hardware actually present on this host."""
    detected = detect_hardware("auto", kfd_root=kfd_root, drm_root=drm_root, meminfo=meminfo)
    out = ["auto"]
    if detected.name not in out:
        out.append(detected.name)
    if "generic" not in out:
        out.append("generic")
    return out
