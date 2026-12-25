"""Tests for AMD hardware profile detection (R9700, Strix Halo, generic)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llama_handler.hardware import PROFILES, decode_kfd_gfx_version, detect_hardware


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_decode_kfd_gfx_version():
    assert decode_kfd_gfx_version(120001) == "gfx1201"
    assert decode_kfd_gfx_version(110501) == "gfx1151"
    assert decode_kfd_gfx_version(110000) == "gfx1100"
    assert decode_kfd_gfx_version(0) is None
    assert decode_kfd_gfx_version(-1) is None


def test_detect_r9700_from_sysfs(tmp_path: Path):
    kfd = tmp_path / "kfd"
    drm = tmp_path / "drm"
    meminfo = tmp_path / "meminfo"
    _write(kfd / "0" / "properties", "gfx_target_version 0\n")
    _write(kfd / "1" / "properties", "gfx_target_version 120001\n")
    _write(drm / "card1" / "device" / "uevent", "DRIVER=amdgpu\nPCI_ID=1002:7551\n")
    _write(drm / "card1" / "device" / "mem_info_vram_total", str(32 * 1024**3))
    _write(meminfo, "MemTotal:       65536000 kB\n")

    hw = detect_hardware(kfd_root=kfd, drm_root=drm, meminfo=meminfo)
    assert hw.name == "r9700"
    assert hw.gfx_target == "gfx1201"
    assert hw.unified_memory is False
    assert hw.default_parallel == 4
    assert hw.vram_mib == 32768
    assert hw.ram_mib == 64000
    assert hw.llama_extra_env == {}


def test_detect_strix_halo_from_kfd(tmp_path: Path):
    kfd = tmp_path / "kfd"
    drm = tmp_path / "drm"
    meminfo = tmp_path / "meminfo"
    _write(kfd / "1" / "properties", "gfx_target_version 110501\n")
    _write(drm / "card0" / "device" / "uevent", "DRIVER=amdgpu\nPCI_ID=1002:1586\n")
    _write(meminfo, "MemTotal:      131072000 kB\n")

    hw = detect_hardware(kfd_root=kfd, drm_root=drm, meminfo=meminfo)
    assert hw.name == "strix-halo"
    assert hw.gfx_target == "gfx1151"
    assert hw.unified_memory is True
    assert hw.default_parallel == 4
    assert hw.radiance_placement == "all_vram"
    assert hw.radiance_prefix_cache_mib is None
    assert hw.radiance_gpu_headroom_mib == 4096
    assert hw.llama_extra_env["HSA_ENABLE_SDMA"] == "0"
    assert hw.llama_extra_env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] == "1"


def test_detect_generic_fallback(tmp_path: Path):
    hw = detect_hardware(
        kfd_root=tmp_path / "missing_kfd",
        drm_root=tmp_path / "missing_drm",
        meminfo=tmp_path / "missing_mem",
    )
    assert hw.name == "generic"
    assert hw.default_parallel == PROFILES["generic"].default_parallel


def test_profile_override_and_invalid(tmp_path: Path):
    hw = detect_hardware(
        "strix-halo",
        kfd_root=tmp_path / "none",
        drm_root=tmp_path / "none2",
        meminfo=tmp_path / "none3",
    )
    assert hw.name == "strix-halo"
    assert hw.unified_memory is True

    with pytest.raises(ValueError, match="unknown hardware profile"):
        detect_hardware("nonexistent-gpu")
