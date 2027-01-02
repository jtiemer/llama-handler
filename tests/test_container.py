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
    assert "HF_HUB_OFFLINE=1" in cmd
    assert f"{tmp_path.resolve()}:/root/.cache/huggingface:ro" in cmd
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
    assert "HF_HUB_OFFLINE=1" in cmd
    assert f"{(tmp_path / 'hub').resolve()}:/models:ro" in cmd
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


def test_detect_runtime_prefers_podman_falls_back_to_docker(monkeypatch):
    container.set_runtime_override(None)
    monkeypatch.delenv("LLAMA_HANDLER_RUNTIME", raising=False)

    monkeypatch.setattr(
        container.shutil, "which", lambda name: f"/usr/bin/{name}" if name in {"podman", "docker"} else None
    )
    assert container.detect_runtime() == "podman"

    monkeypatch.setattr(
        container.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None
    )
    assert container.detect_runtime() == "docker"

    monkeypatch.setattr(container.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit) as exc:
        container.detect_runtime()
    assert exc.value.code == 1


def test_container_exists_and_image_name_for_podman_vs_docker(monkeypatch):
    seen: list[list[str]] = []

    class FakeProc:
        returncode = 0

    monkeypatch.setattr(container, "run_cmd", lambda cmd, **kw: (seen.append(list(cmd)), FakeProc())[1])

    monkeypatch.setattr(container, "get_runtime", lambda: "podman")
    assert container.container_exists("llama-rocm") is True
    assert seen[-1] == ["podman", "container", "exists", "llama-rocm"]

    monkeypatch.setattr(container, "get_runtime", lambda: "docker")
    assert container.container_exists("llama-rocm") is True
    assert seen[-1] == ["docker", "container", "inspect", "llama-rocm"]

    assert container.image_name_from_info({"ImageName": "podman-img"}, "fallback") == "podman-img"
    assert container.image_name_from_info({"Config": {"Image": "docker-img"}}, "fallback") == "docker-img"
    assert container.image_name_from_info({}, "fallback") == "fallback"


def test_build_cmds_docker_omits_podman_annotation_and_uses_group_add(tmp_path: Path, monkeypatch):
    rad_cfg = tmp_path / "radiance.yaml"
    rad_cfg.write_text("server: {host: 127.0.0.1, port: 8080}\nmodels: {}\n")
    monkeypatch.delenv("RADIANCE_API_KEY", raising=False)

    class FakeGrp:
        def __init__(self, gid: int) -> None:
            self.gr_gid = gid

    monkeypatch.setattr(container.grp, "getgrnam", lambda n: FakeGrp(989 if n == "render" else 986))

    llama_docker = container.build_llama_create_cmd(
        "llama-rocm",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=[],
        runtime="docker",
    )
    assert llama_docker[0] == "docker"
    assert "run.oci.keep_original_groups=1" not in llama_docker
    assert "--group-add" in llama_docker and "989" in llama_docker and "986" in llama_docker

    llama_podman = container.build_llama_create_cmd(
        "llama-rocm",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=[],
        runtime="podman",
    )
    assert llama_podman[0] == "podman"
    assert "run.oci.keep_original_groups=1" in llama_podman

    rad_docker = container.build_radiance_create_cmd(
        port=8080,
        hf_cache=tmp_path,
        radiance_config=rad_cfg,
        runtime="docker",
    )
    assert rad_docker[0] == "docker"
    assert "run.oci.keep_original_groups=1" not in rad_docker
    assert "--group-add" in rad_docker and "989" in rad_docker


def test_build_cmds_apply_memory_limit_and_vram_margin(tmp_path: Path, monkeypatch):
    rad_cfg = tmp_path / "radiance.yaml"
    rad_cfg.write_text("server: {host: 127.0.0.1, port: 8080}\nmodels: {}\n")
    monkeypatch.delenv("RADIANCE_API_KEY", raising=False)

    llama_cmd = container.build_llama_create_cmd(
        "llama-vulkan",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=2048,
        extra_args=[],
        memory_limit_mib=32768,
        runtime="podman",
    )
    assert "--memory" in llama_cmd and "32768m" in llama_cmd
    assert "--models-memory-margin" in llama_cmd and "2048" in llama_cmd

    llama_disabled = container.build_llama_create_cmd(
        "llama-vulkan",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=0,
        extra_args=[],
        memory_limit_mib=None,
        runtime="podman",
    )
    assert "--memory" not in llama_disabled
    assert "--models-memory-margin" not in llama_disabled

    rad_cmd = container.build_radiance_create_cmd(
        port=8080,
        hf_cache=tmp_path,
        radiance_config=rad_cfg,
        memory_limit_mib=24576,
        runtime="podman",
    )
    assert "--memory" in rad_cmd and "24576m" in rad_cmd

    webui_json = tmp_path / "llama-webui.json"
    webui_json.write_text('{"theme": "dark"}\n', encoding="utf-8")
    llama_with_webui = container.build_llama_create_cmd(
        "llama-rocm",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=2048,
        extra_args=[],
        webui_config_path=webui_json,
        runtime="podman",
    )
    assert f"{webui_json.resolve().parent}:/etc/llama-handler:ro" in llama_with_webui
    assert "--webui-config-file" in llama_with_webui
    idx = llama_with_webui.index("--webui-config-file")
    assert llama_with_webui[idx + 1] == "/etc/llama-handler/llama-webui.json"

    llama_no_webui = container.build_llama_create_cmd(
        "llama-rocm",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=2048,
        extra_args=[],
        webui_config_path=webui_json,
        no_webui=True,
        runtime="podman",
    )
    assert "--no-webui" in llama_no_webui
    assert "--webui-config-file" not in llama_no_webui
    assert f"{webui_json.resolve().parent}:/etc/llama-handler:ro" not in llama_no_webui


def test_probe_tcp_port_and_wait_for_port_free(monkeypatch, capsys):
    import socket

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        assert container.probe_tcp_port("127.0.0.1", port) == "in_use"
    finally:
        srv.close()
    assert container.probe_tcp_port("127.0.0.1", port) == "free"

    # Simulated TIME_WAIT clearing on 3rd probe
    states = iter(["time_wait", "time_wait", "free"])
    monkeypatch.setattr(container, "probe_tcp_port", lambda h, p: next(states))
    container.wait_for_port_free("127.0.0.1", 8080, time_wait_timeout=5.0, poll_interval=0.01)
    err = capsys.readouterr().err
    assert "TIME_WAIT" in err
    assert "now free" in err

    # Active listener stays in_use -> fails fast after in_use_timeout
    monkeypatch.setattr(container, "probe_tcp_port", lambda h, p: "in_use")
    with pytest.raises(SystemExit) as exc:
        container.wait_for_port_free("127.0.0.1", 8080, in_use_timeout=0.03, poll_interval=0.01)
    assert exc.value.code == 1
    assert "already in use" in capsys.readouterr().err


def test_host_ports_preflight_fallback_and_shlex_extra(tmp_path: Path, monkeypatch):
    # NAT port extraction + Radiance --network host label fallback
    assert container.host_ports_from_info(
        {"NetworkSettings": {"Ports": {"8080/tcp": [{"HostPort": "9090"}]}}}
    ) == [9090]
    assert container.host_ports_from_info({"Config": {"Labels": {"llama-handler.port": "8123"}}}) == [8123]
    assert container.host_ports_from_info({}) == []

    # Preflight falls back to running container's published port when configured port is unreachable
    monkeypatch.setattr(
        container,
        "detect_live_engine",
        lambda host, port: "llama" if port == 9090 else None,
    )
    monkeypatch.setattr(
        container,
        "find_running_targets",
        lambda exclude=None: [
            ("llama-vulkan", {"NetworkSettings": {"Ports": {"8080/tcp": [{"HostPort": "9090"}]}}})
        ],
    )
    assert container.preflight_port_and_engine("127.0.0.1", 8080) == (9090, "llama")

    # --extra with spaces splits cleanly via shlex.split and loopback vs --lan binding
    cmd_loop = container.build_llama_create_cmd(
        "llama-vulkan",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=["--ctx-size 4096", "--threads 8"],
        lan=False,
        runtime="podman",
    )
    assert "127.0.0.1:8080:8080" in cmd_loop
    assert cmd_loop[-4:] == ["--ctx-size", "4096", "--threads", "8"]

    cmd_lan = container.build_llama_create_cmd(
        "llama-vulkan",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=[],
        lan=True,
        runtime="podman",
    )
    assert "8080:8080" in cmd_lan
    assert "127.0.0.1:8080:8080" not in cmd_lan


def test_build_cmds_stopped_create_mode_and_image_override(tmp_path: Path, monkeypatch):
    rad_cfg = tmp_path / "radiance.yaml"
    rad_cfg.write_text("server: {host: 127.0.0.1, port: 8080}\nmodels: {}\n")
    monkeypatch.delenv("RADIANCE_API_KEY", raising=False)

    llama_create = container.build_llama_create_cmd(
        "llama-vulkan",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=[],
        runtime="podman",
        start=False,
        image_override="ghcr.io/ggml-org/llama.cpp:server-vulkan-b5432",
    )
    assert llama_create[:2] == ["podman", "create"]
    assert "-d" not in llama_create
    assert "ghcr.io/ggml-org/llama.cpp:server-vulkan-b5432" in llama_create

    rad_create = container.build_radiance_create_cmd(
        port=8080,
        hf_cache=tmp_path,
        radiance_config=rad_cfg,
        runtime="podman",
        start=False,
        image_override="docker.io/stilldeadcode/radiance:v0.6.1",
    )
    assert rad_create[:2] == ["podman", "create"]
    assert "-d" not in rad_create
    assert "docker.io/stilldeadcode/radiance:v0.6.1" in rad_create


def test_rewrite_create_command_toggles_run_create_and_updates_image():
    saved_run = [
        "/usr/bin/podman",
        "run",
        "-d",
        "--name",
        "radiance",
        "stilldeadcode/radiance:latest",
        "--config",
        "/etc/radiance/radiance.yaml",
    ]
    stopped = container.rewrite_create_command(
        saved_run,
        start=False,
        old_image="docker.io/stilldeadcode/radiance:latest",
        new_image="docker.io/stilldeadcode/radiance:v0.6.1",
    )
    assert stopped == [
        "/usr/bin/podman",
        "create",
        "--name",
        "radiance",
        "docker.io/stilldeadcode/radiance:v0.6.1",
        "--config",
        "/etc/radiance/radiance.yaml",
    ]

    started = container.rewrite_create_command(
        stopped,
        start=True,
        old_image="docker.io/stilldeadcode/radiance:v0.6.1",
        new_image="docker.io/stilldeadcode/radiance:v0.7.0",
    )
    assert started == [
        "/usr/bin/podman",
        "run",
        "-d",
        "--name",
        "radiance",
        "docker.io/stilldeadcode/radiance:v0.7.0",
        "--config",
        "/etc/radiance/radiance.yaml",
    ]


def test_config_mounts_use_parent_directory_for_live_atomic_reload(tmp_path: Path, monkeypatch):
    """Radiance and llama Web UI mount config parent directories so os.replace() reloads work live."""
    monkeypatch.delenv("RADIANCE_API_KEY", raising=False)
    gen_dir = tmp_path / "generated"
    gen_dir.mkdir()
    rad_cfg = gen_dir / "custom-radiance.yaml"
    rad_cfg.write_text("server: {host: 127.0.0.1, port: 8080}\nmodels: {}\n", encoding="utf-8")
    webui_cfg = gen_dir / "custom-webui.json"
    webui_cfg.write_text('{"theme": "dark"}\n', encoding="utf-8")

    rad_cmd = container.build_radiance_create_cmd(
        port=8080,
        hf_cache=tmp_path,
        radiance_config=rad_cfg,
        runtime="podman",
    )
    assert f"{gen_dir.resolve()}:/etc/radiance:ro" in rad_cmd
    assert f"{rad_cfg.resolve()}:/etc/radiance/radiance.yaml:ro" not in rad_cmd
    cfg_idx = rad_cmd.index("--config")
    assert rad_cmd[cfg_idx + 1] == "/etc/radiance/custom-radiance.yaml"

    llama_cmd = container.build_llama_create_cmd(
        "llama-vulkan",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=[],
        webui_config_path=webui_cfg,
        runtime="podman",
    )
    assert f"{gen_dir.resolve()}:/etc/llama-handler:ro" in llama_cmd
    wb_idx = llama_cmd.index("--webui-config-file")
    assert llama_cmd[wb_idx + 1] == "/etc/llama-handler/custom-webui.json"


def test_shared_bridge_network_keeps_loopback_isolation(tmp_path: Path, monkeypatch, capsys):
    """Bridge network (`llama-paddock`) attaches both engines while keeping host binds on 127.0.0.1."""
    monkeypatch.delenv("RADIANCE_API_KEY", raising=False)
    monkeypatch.delenv("LLAMA_HANDLER_NETWORK", raising=False)
    gen_dir = tmp_path / "generated"
    gen_dir.mkdir()
    rad_cfg = gen_dir / "radiance.yaml"
    rad_cfg.write_text("server: {host: 0.0.0.0, port: 8080}\nmodels: {}\n", encoding="utf-8")

    llama_cmd = container.build_llama_create_cmd(
        "llama-rocm",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=[],
        runtime="podman",
        network="llama-paddock",
    )
    net_idx = llama_cmd.index("--network")
    assert llama_cmd[net_idx + 1] == "llama-paddock"
    assert "127.0.0.1:8080:8080" in llama_cmd
    assert "8080:8080" not in llama_cmd

    rad_cmd = container.build_radiance_create_cmd(
        port=8080,
        hf_cache=tmp_path,
        radiance_config=rad_cfg,
        runtime="podman",
        network="llama-paddock",
    )
    rnet_idx = rad_cmd.index("--network")
    assert rad_cmd[rnet_idx + 1] == "llama-paddock"
    assert "127.0.0.1:8080:8080" in rad_cmd
    assert "8080:8080" not in rad_cmd
    assert "RADIANCE_API_KEY" in capsys.readouterr().err


def test_get_container_network_precedence_and_radiance_host(tmp_path: Path, monkeypatch):
    """CLI override > env var > models-config.yaml; bridge network binds 0.0.0.0 inside container."""
    from llama_handler.config import build_radiance_doc, get_container_network, load_master_config

    cfg_path = tmp_path / "models-config.yaml"
    cfg_path.write_text(
        "version: 1\nnetwork: llama-paddock\nhardware:\n  profile: r9700\nmodels: {}\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LLAMA_HANDLER_NETWORK", raising=False)
    cfg = load_master_config(cfg_path, hf_cache_override=str(tmp_path))

    assert get_container_network(cfg) == "llama-paddock"
    assert get_container_network(cfg, "default") is None
    assert get_container_network(cfg, "custom-net") == "custom-net"

    monkeypatch.setenv("LLAMA_HANDLER_NETWORK", "env-net")
    assert get_container_network(cfg) == "env-net"
    assert get_container_network(cfg, "cli-net") == "cli-net"

    doc_host = build_radiance_doc(cfg, port=8080, lan=False, container_network=None)
    assert doc_host["server"]["host"] == "127.0.0.1"

    doc_bridge = build_radiance_doc(cfg, port=8080, lan=False, container_network="llama-paddock")
    assert doc_bridge["server"]["host"] == "0.0.0.0"  # noqa: S104 - isolated container namespace


def test_radiance_pcie_link_width_mask_mounts(tmp_path: Path, monkeypatch):
    """Optional radiance.pcie_link_width_mask adds read-only --mount flags for existing sysfs hops."""
    from llama_handler.config import load_master_config

    cfg_path = tmp_path / "models-config.yaml"
    hop_path = "/sys/devices/pci0000:00/0000:00:01.2/max_link_width"
    cfg_path.write_text(
        "version: 1\n"
        "hardware:\n"
        "  profile: r9700\n"
        "radiance:\n"
        "  pcie_link_width_mask:\n"
        "    width: 16\n"
        "    sysfs_paths:\n"
        f"      - {hop_path}\n"
        "models: {}\n",
        encoding="utf-8",
    )
    cfg = load_master_config(cfg_path, hf_cache_override=str(tmp_path))
    rad_cfg = tmp_path / "generated" / "radiance.yaml"
    rad_cfg.parent.mkdir(parents=True, exist_ok=True)
    rad_cfg.write_text("models: {}\n", encoding="utf-8")

    orig_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: True if str(self) == hop_path else orig_exists(self))
    monkeypatch.setenv("RADIANCE_API_KEY", "test-key")

    cmd = container.build_radiance_create_cmd(
        port=8080,
        hf_cache=tmp_path,
        radiance_config=rad_cfg,
        runtime="podman",
        cfg=cfg,
    )
    mask_file = rad_cfg.parent / "pcie_max_link_width_16"
    assert mask_file.read_text(encoding="utf-8") == "16\n"
    assert "--mount" in cmd
    assert f"type=bind,source={mask_file},destination={hop_path},ro=true" in cmd


def test_radiance_pcie_link_width_mask_dry_run_and_validation(tmp_path: Path, monkeypatch):
    """dry_run avoids writing the mask file, while invalid width or sysfs path fails fast."""
    import pytest

    from llama_handler.config import load_master_config

    hop_path = "/sys/devices/pci0000:00/0000:00:01.2/max_link_width"
    rad_cfg = tmp_path / "generated" / "radiance.yaml"
    rad_cfg.parent.mkdir(parents=True, exist_ok=True)
    rad_cfg.write_text("models: {}\n", encoding="utf-8")
    monkeypatch.setenv("RADIANCE_API_KEY", "test-key")
    orig_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: True if str(self) == hop_path else orig_exists(self))

    # dry_run emits --mount without creating the mask file on disk
    cfg_dry = tmp_path / "dry.yaml"
    cfg_dry.write_text(
        "version: 1\n"
        "hardware:\n  profile: r9700\n"
        "radiance:\n  pcie_link_width_mask:\n    width: 16\n    sysfs_paths:\n"
        f"      - {hop_path}\n"
        "models: {}\n",
        encoding="utf-8",
    )
    cmd = container.build_radiance_create_cmd(
        port=8080,
        hf_cache=tmp_path,
        radiance_config=rad_cfg,
        runtime="podman",
        cfg=load_master_config(cfg_dry, hf_cache_override=str(tmp_path)),
        dry_run=True,
    )
    mask_file = rad_cfg.parent / "pcie_max_link_width_16"
    assert not mask_file.exists()
    assert f"type=bind,source={mask_file},destination={hop_path},ro=true" in cmd

    # Invalid width (boolean or non-positive) fails fast
    cfg_bad_width = tmp_path / "bad_width.yaml"
    cfg_bad_width.write_text(
        "version: 1\n"
        "hardware:\n  profile: r9700\n"
        "radiance:\n  pcie_link_width_mask:\n    width: 0\n    sysfs_paths:\n"
        f"      - {hop_path}\n"
        "models: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        container.build_radiance_create_cmd(
            port=8080,
            hf_cache=tmp_path,
            radiance_config=rad_cfg,
            runtime="podman",
            cfg=load_master_config(cfg_bad_width, hf_cache_override=str(tmp_path)),
            dry_run=True,
        )

    # Invalid sysfs path outside /sys/devices/.../max_link_width fails fast
    cfg_bad_path = tmp_path / "bad_path.yaml"
    cfg_bad_path.write_text(
        "version: 1\n"
        "hardware:\n  profile: r9700\n"
        "radiance:\n  pcie_link_width_mask:\n    width: 16\n    sysfs_paths:\n"
        "      - /etc/passwd\n"
        "models: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        container.build_radiance_create_cmd(
            port=8080,
            hf_cache=tmp_path,
            radiance_config=rad_cfg,
            runtime="podman",
            cfg=load_master_config(cfg_bad_path, hf_cache_override=str(tmp_path)),
            dry_run=True,
        )
