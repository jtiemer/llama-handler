"""Tests for podman command builders, Radiance auth/seccomp, and idle-gated switching."""

from __future__ import annotations

from pathlib import Path

import pytest

from llama_handler import container
from llama_handler.engines import BusyReport
from llama_handler.hardware import PROFILES


def test_build_llama_rocm_strix_halo_injects_unified_env(tmp_path: Path):
    cmd = container.build_llama_create_cmd(
        "llama-rocm",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=["--ctx-size 4096"],
        lan=False,
        hardware=PROFILES["strix-halo"],
    )
    assert "--device" in cmd and "/dev/kfd" in cmd
    assert "HSA_ENABLE_SDMA=0" in cmd
    assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY=1" in cmd
    assert "127.0.0.1:8080:8080" in cmd
    # --extra with spaces is shlex.split cleanly
    assert "--ctx-size" in cmd and "4096" in cmd


def test_build_radiance_create_cmd_loopback_and_lan_guard(tmp_path: Path, monkeypatch):
    rad_cfg = tmp_path / "radiance.yaml"
    rad_cfg.write_text("server: {host: 127.0.0.1, port: 8080}\nmodels: {}\n")
    monkeypatch.delenv("RADIANCE_API_KEY", raising=False)

    cmd = container.build_radiance_create_cmd(
        port=8080,
        hf_cache=tmp_path,
        radiance_config=rad_cfg,
        lan=False,
        seccomp="bundled",
    )
    assert "--network" in cmd and "host" in cmd
    assert "--ulimit" in cmd and "memlock=-1" in cmd
    assert any(a.startswith("seccomp=") and a.endswith("seccomp-radiance.json") for a in cmd)
    assert "RADIANCE_API_KEY" not in cmd

    # --lan without RADIANCE_API_KEY fails closed unless --allow-keyless-lan
    with pytest.raises(SystemExit) as exc:
        container.build_radiance_create_cmd(
            port=8080,
            hf_cache=tmp_path,
            radiance_config=rad_cfg,
            lan=True,
        )
    assert exc.value.code == 1

    # With RADIANCE_API_KEY in env, passes `-e RADIANCE_API_KEY` (value NOT in argv!)
    monkeypatch.setenv("RADIANCE_API_KEY", "super-secret-value")
    cmd_lan = container.build_radiance_create_cmd(
        port=8080,
        hf_cache=tmp_path,
        radiance_config=rad_cfg,
        lan=True,
    )
    assert "-e" in cmd_lan and "RADIANCE_API_KEY" in cmd_lan
    assert not any("super-secret-value" in tok for tok in cmd_lan)


def test_stop_other_running_targets_refuses_busy_unless_forced(monkeypatch):
    stopped: list[str] = []
    monkeypatch.setattr(
        container,
        "find_running_targets",
        lambda exclude=None: [("llama-vulkan", {"Config": {"Labels": {"llama-handler.port": "8080"}}})],
    )
    monkeypatch.setattr(
        container,
        "check_engine_busy",
        lambda host, port, engine: BusyReport(
            busy=True, in_flight=2, waiting=0, details=["m1: 2 active slot(s)"]
        ),
    )
    monkeypatch.setattr(container, "run_cmd", lambda cmd, **kw: stopped.append(" ".join(cmd)))

    # Without --force: must fail and NOT stop the busy container
    with pytest.raises(SystemExit) as exc:
        container.stop_other_running_targets("radiance", "127.0.0.1", 8080, force=False)
    assert exc.value.code == 1
    assert stopped == []

    # With --force: stops it
    container.stop_other_running_targets("radiance", "127.0.0.1", 8080, force=True)
    assert stopped == ["podman stop llama-vulkan"]


def test_stop_other_running_targets_stops_idle(monkeypatch):
    stopped: list[str] = []
    monkeypatch.setattr(
        container,
        "find_running_targets",
        lambda exclude=None: [("radiance", {"Config": {"Labels": {"llama-handler.port": "8080"}}})],
    )
    monkeypatch.setattr(
        container,
        "check_engine_busy",
        lambda host, port, engine: BusyReport(busy=False, in_flight=0, waiting=0),
    )
    monkeypatch.setattr(container, "run_cmd", lambda cmd, **kw: stopped.append(" ".join(cmd)))

    container.stop_other_running_targets("llama-rocm", "127.0.0.1", 8080, force=False)
    assert stopped == ["podman stop radiance"]
