"""Tests for the internal Podman Quadlet / Docker lifecycle backend."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_handler import container as container_module
from llama_handler import lifecycle

IMAGE = "example.test/llm:latest"


def _cmd(runtime: str = "podman") -> list[str]:
    return [
        runtime,
        "run",
        "-d",
        "--name",
        "radiance",
        "--label",
        "llama-handler.target=radiance",
        "--network",
        "llama-paddock",
        "-p",
        "127.0.0.1:8080:8080",
        "--device",
        "/dev/kfd",
        "--annotation",
        "run.oci.keep_original_groups=1",
        "--security-opt",
        "seccomp=unconfined",
        "--ulimit",
        "memlock=-1",
        "--restart",
        "unless-stopped",
        "--memory",
        "49152m",
        "-e",
        "RADIANCE_API_KEY",
        "-v",
        "/models:/models:ro",
        "--mount",
        "type=bind,source=/tmp/mask,destination=/sys/max_link_width,ro=true",
        IMAGE,
        "--config",
        "/etc/radiance/radiance.yaml",
    ]


def _runner(calls: list[list[str]], *, active: bool = False):
    def run(cmd: list[str], **_kwargs):
        calls.append(list(cmd))
        if cmd[:3] == ["systemctl", "--user", "is-system-running"]:
            return SimpleNamespace(returncode=0, stdout="running\n", stderr="")
        if cmd[:3] == ["systemctl", "--user", "is-active"]:
            return SimpleNamespace(
                returncode=0 if active else 3,
                stdout=("active\n" if active else "inactive\n"),
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return run


def test_render_quadlet_preserves_create_argv_and_restart_policy():
    unit = lifecycle.render_quadlet(_cmd(), name="radiance", image=IMAGE)

    assert "ContainerName=radiance" in unit
    assert f"Image={IMAGE}" in unit
    assert "Restart=always" in unit
    assert "Exec=--config /etc/radiance/radiance.yaml" in unit
    for arg in (
        "--network",
        "llama-paddock",
        "-p",
        "127.0.0.1:8080:8080",
        "--device",
        "/dev/kfd",
        "--annotation",
        "run.oci.keep_original_groups=1",
        "--security-opt",
        "seccomp=unconfined",
        "--ulimit",
        "memlock=-1",
        "--memory",
        "49152m",
        "-e",
        "RADIANCE_API_KEY",
        "-v",
        "/models:/models:ro",
        "--mount",
        "type=bind,source=/tmp/mask,destination=/sys/max_link_width,ro=true",
    ):
        assert f"PodmanArgs={arg}" in unit
    assert "PodmanArgs=--restart" not in unit
    assert "PodmanArgs=--name" not in unit


def test_podman_uses_quadlet_and_docker_uses_direct_container(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lifecycle.shutil, "which", lambda name: f"/usr/bin/{name}")
    podman_calls: list[list[str]] = []
    lifecycle.lifecycle_create(
        _cmd(),
        runtime="podman",
        name="radiance",
        image=IMAGE,
        home=tmp_path,
        runner=_runner(podman_calls),
    )

    assert lifecycle.quadlet_path("radiance", home=tmp_path).is_file()
    assert ["systemctl", "--user", "daemon-reload"] in podman_calls
    assert ["systemctl", "--user", "start", "radiance.service"] in podman_calls
    assert not any("enable" in call for call in podman_calls)

    docker_home = tmp_path / "docker-home"
    docker_calls: list[list[str]] = []
    docker_cmd = _cmd("docker")
    lifecycle.lifecycle_create(
        docker_cmd,
        runtime="docker",
        name="radiance",
        image=IMAGE,
        home=docker_home,
        runner=_runner(docker_calls),
    )
    assert docker_calls[-1] == docker_cmd
    assert not lifecycle.quadlet_path("radiance", home=docker_home).exists()


def test_quadlet_stopped_state_and_lifecycle_commands(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lifecycle.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls: list[list[str]] = []
    runner = _runner(calls)
    lifecycle.install_quadlet(_cmd(), name="radiance", image=IMAGE, home=tmp_path, runner=runner)

    info = lifecycle.quadlet_info("radiance", home=tmp_path, runner=runner)
    assert info is not None
    assert info["State"] == {"Running": False, "Status": "exited"}
    assert info["NetworkSettings"]["Ports"]["8080/tcp"][0]["HostPort"] == "8080"
    assert info["Config"]["CreateCommand"][1] == "run"

    lifecycle.lifecycle_start("radiance", runtime="podman", home=tmp_path, runner=runner)
    lifecycle.lifecycle_stop("radiance", runtime="podman", home=tmp_path, runner=runner)
    lifecycle.lifecycle_restart("radiance", runtime="podman", home=tmp_path, runner=runner)
    assert ["systemctl", "--user", "start", "radiance.service"] in calls
    assert ["systemctl", "--user", "stop", "radiance.service"] in calls
    assert ["systemctl", "--user", "restart", "radiance.service"] in calls

    lifecycle.lifecycle_remove("radiance", runtime="podman", home=tmp_path, runner=runner)
    assert not lifecycle.quadlet_path("radiance", home=tmp_path).exists()


def test_log_commands_keep_direct_runtime_shape(tmp_path: Path):
    assert lifecycle.container_log_command("radiance", runtime="docker", timestamps=True, home=tmp_path) == [
        "docker",
        "logs",
        "--timestamps",
        "radiance",
    ]


def test_only_lifecycle_owned_units_are_managed(tmp_path: Path):
    foreign = lifecycle.quadlet_path("caddy-llm", home=tmp_path)
    foreign.parent.mkdir(parents=True, exist_ok=True)
    foreign.write_text("[Container]\nImage=caddy:latest\n", encoding="utf-8")

    assert not lifecycle.quadlet_unit_exists("caddy-llm", home=tmp_path)
    assert lifecycle.quadlet_info("caddy-llm", home=tmp_path) is None

    owned = lifecycle.quadlet_path("radiance", home=tmp_path)
    owned.write_text(
        "[Unit]\nDescription=llama-handler managed container radiance\n"
        "[Container]\nImage=example.test/llm:latest\n",
        encoding="utf-8",
    )
    assert lifecycle.quadlet_unit_exists("radiance", home=tmp_path)


def test_unit_fallback_preserves_restart_and_native_options(tmp_path: Path):
    unit = lifecycle.quadlet_path("radiance", home=tmp_path)
    unit.parent.mkdir(parents=True, exist_ok=True)
    unit.write_text(
        "[Unit]\nDescription=llama-handler managed container radiance\n"
        "[Container]\nImage=example.test/llm:latest\n"
        "Network=llama-paddock\nPublishPort=127.0.0.1:8080:8080\n"
        "Volume=/models:/models:ro\n"
        "[Service]\nRestart=always\n",
        encoding="utf-8",
    )

    cmd = lifecycle.quadlet_create_command("radiance", home=tmp_path)
    assert cmd is not None
    for option in ("--restart", "always", "--network", "llama-paddock", "--publish", "--volume"):
        assert option in cmd


def test_stopped_unit_is_not_enabled_or_started(tmp_path: Path):
    calls: list[list[str]] = []
    lifecycle.install_quadlet(
        _cmd(), name="radiance", image=IMAGE, start=False, home=tmp_path, runner=_runner(calls)
    )

    unit = lifecycle.quadlet_path("radiance", home=tmp_path).read_text(encoding="utf-8")
    assert "[Install]" not in unit
    assert not any("enable" in call for call in calls)
    assert not any(call[-1:] == ["radiance.service"] and "start" in call for call in calls)


def test_image_id_and_journal_normalization(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lifecycle.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls: list[list[str]] = []
    lifecycle.install_quadlet(_cmd(), name="radiance", image=IMAGE, home=tmp_path, runner=_runner(calls))

    def runner(cmd: list[str], **kwargs):
        calls.append(list(cmd))
        if cmd[:3] == ["systemctl", "--user", "is-active"]:
            return SimpleNamespace(returncode=3, stdout="inactive\n", stderr="")
        if cmd[:3] == ["podman", "image", "inspect"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps([{"Id": "sha256:abc"}]), stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    info = lifecycle.quadlet_info("radiance", home=tmp_path, runner=runner)
    assert info is not None
    assert info["Image"] == "sha256:abc"
    assert info["ImageName"] == IMAGE

    lines = lifecycle.normalize_journal_logs(
        json.dumps({"__REALTIME_TIMESTAMP": "1704067200000000", "MESSAGE": "ready"})
    )
    assert lines == ["2024-01-01T00:00:00Z ready"]


def test_docker_remove_and_logs_ignore_quadlet_state(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lifecycle.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls: list[list[str]] = []
    lifecycle.install_quadlet(_cmd(), name="radiance", image=IMAGE, home=tmp_path, runner=_runner(calls))

    lifecycle.lifecycle_remove("radiance", runtime="docker", home=tmp_path, runner=_runner(calls))
    assert lifecycle.quadlet_path("radiance", home=tmp_path).is_file()
    assert lifecycle.container_log_command("radiance", runtime="docker", timestamps=True, home=tmp_path) == [
        "docker",
        "logs",
        "--timestamps",
        "radiance",
    ]


def test_stop_rewrites_boot_install_and_start_restores_it(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lifecycle.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls: list[list[str]] = []
    runner = _runner(calls)
    lifecycle.install_quadlet(_cmd(), name="radiance", image=IMAGE, home=tmp_path, runner=runner)

    lifecycle.lifecycle_stop("radiance", runtime="podman", home=tmp_path, runner=runner)
    stopped_unit = lifecycle.quadlet_path("radiance", home=tmp_path).read_text(encoding="utf-8")
    assert "[Install]" not in stopped_unit

    lifecycle.lifecycle_start("radiance", runtime="podman", home=tmp_path, runner=runner)
    started_unit = lifecycle.quadlet_path("radiance", home=tmp_path).read_text(encoding="utf-8")
    assert "[Install]" in started_unit


def test_foreign_unit_is_preserved_and_uses_direct_backend(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lifecycle.shutil, "which", lambda name: f"/usr/bin/{name}")
    foreign = lifecycle.quadlet_path("radiance", home=tmp_path)
    foreign.parent.mkdir(parents=True, exist_ok=True)
    original = "[Container]\nImage=manually-managed:latest\n"
    foreign.write_text(original, encoding="utf-8")
    calls: list[list[str]] = []
    cmd = _cmd()

    lifecycle.lifecycle_create(
        cmd, runtime="podman", name="radiance", image=IMAGE, home=tmp_path, runner=_runner(calls)
    )

    assert foreign.read_text(encoding="utf-8") == original
    assert calls[-1] == cmd


def test_direct_fallback_replays_stopped_create(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lifecycle.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls: list[list[str]] = []
    create_cmd = _cmd()
    create_cmd[1] = "create"
    lifecycle.install_quadlet(
        create_cmd,
        name="radiance",
        image=IMAGE,
        start=False,
        home=tmp_path,
        runner=_runner(calls),
    )

    def runner(cmd: list[str], **kwargs):
        calls.append(list(cmd))
        if cmd[:3] == ["systemctl", "--user", "is-system-running"]:
            return SimpleNamespace(returncode=1, stdout="offline\n", stderr="")
        if cmd[:3] == ["podman", "container", "exists"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="no such container")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    lifecycle.lifecycle_start("radiance", runtime="podman", home=tmp_path, runner=runner)
    replay = next(call for call in calls if len(call) > 1 and call[1] == "run")
    assert "-d" in replay
    assert not lifecycle.quadlet_path("radiance", home=tmp_path).exists()


def test_quadlet_inspect_propagates_daemon_errors(monkeypatch):
    monkeypatch.setattr(container_module, "get_runtime", lambda: "podman")
    monkeypatch.setattr(container_module, "quadlet_unit_exists", lambda name: True)

    def runner(cmd: list[str], **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="cannot connect to Podman socket")

    monkeypatch.setattr(container_module, "run_cmd", runner)
    with pytest.raises(subprocess.CalledProcessError):
        container_module.container_info("radiance")


def test_remove_propagates_real_failures(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lifecycle.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls: list[list[str]] = []
    lifecycle.install_quadlet(_cmd(), name="radiance", image=IMAGE, home=tmp_path, runner=_runner(calls))

    def runner(cmd: list[str], **kwargs):
        calls.append(list(cmd))
        if cmd[:3] == ["systemctl", "--user", "is-system-running"]:
            return SimpleNamespace(returncode=0, stdout="running\n", stderr="")
        if cmd[:2] == ["podman", "rm"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="permission denied")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with pytest.raises(subprocess.CalledProcessError):
        lifecycle.lifecycle_remove("radiance", runtime="podman", home=tmp_path, runner=runner)


def test_direct_preflight_propagates_daemon_errors(monkeypatch):
    monkeypatch.setattr(container_module, "get_runtime", lambda: "podman")
    monkeypatch.setattr(container_module, "quadlet_unit_exists", lambda name: False)

    def runner(cmd: list[str], **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="cannot connect to Podman socket")

    monkeypatch.setattr(container_module, "run_cmd", runner)
    with pytest.raises(subprocess.CalledProcessError):
        container_module.container_exists("radiance")


def test_direct_fallback_reapplies_restart_policy(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lifecycle.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls: list[list[str]] = []
    lifecycle.install_quadlet(
        _cmd(), name="radiance", image=IMAGE, start=False, home=tmp_path, runner=_runner(calls)
    )
    fallback_calls: list[list[str]] = []

    def runner(cmd: list[str], **kwargs):
        fallback_calls.append(list(cmd))
        if cmd[:3] == ["systemctl", "--user", "is-system-running"]:
            return SimpleNamespace(returncode=1, stdout="offline\n", stderr="")
        if cmd[:3] == ["podman", "container", "exists"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    lifecycle.lifecycle_start("radiance", runtime="podman", home=tmp_path, runner=runner)
    assert ["podman", "update", "--restart=unless-stopped", "radiance"] in fallback_calls


@pytest.mark.parametrize(("action", "subcommand"), [("restart", "run"), ("stop", "create")])
def test_direct_fallback_replays_missing_container(tmp_path: Path, monkeypatch, action: str, subcommand: str):
    monkeypatch.setattr(lifecycle.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls: list[list[str]] = []
    create_cmd = _cmd()
    create_cmd[1] = "create"
    lifecycle.install_quadlet(
        create_cmd,
        name="radiance",
        image=IMAGE,
        start=False,
        home=tmp_path,
        runner=_runner(calls),
    )
    fallback_calls: list[list[str]] = []

    def runner(cmd: list[str], **kwargs):
        fallback_calls.append(list(cmd))
        if cmd[:3] == ["systemctl", "--user", "is-system-running"]:
            return SimpleNamespace(returncode=1, stdout="offline\n", stderr="")
        if cmd[:3] == ["podman", "container", "exists"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="no such container")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    getattr(lifecycle, f"lifecycle_{action}")("radiance", runtime="podman", home=tmp_path, runner=runner)
    replay = next(call for call in fallback_calls if len(call) > 1 and call[1] == subcommand)
    assert ("-d" in replay) is (subcommand == "run")
    assert not lifecycle.quadlet_path("radiance", home=tmp_path).exists()


def test_quadlet_missing_object_returns_stopped_metadata(monkeypatch):
    monkeypatch.setattr(container_module, "get_runtime", lambda: "podman")
    monkeypatch.setattr(container_module, "quadlet_unit_exists", lambda name: True)
    synthetic = {"State": {"Running": False, "Status": "exited"}}
    monkeypatch.setattr(container_module, "quadlet_info", lambda name, runner: synthetic)

    def runner(cmd: list[str], **kwargs):
        return SimpleNamespace(returncode=125, stdout="", stderr='Error: no such object: "radiance"')

    monkeypatch.setattr(container_module, "run_cmd", runner)
    assert container_module.container_info("radiance") is synthetic


def test_container_exists_tolerates_missing_object(monkeypatch):
    monkeypatch.setattr(container_module, "get_runtime", lambda: "podman")
    monkeypatch.setattr(container_module, "quadlet_unit_exists", lambda name: False)

    def runner(cmd: list[str], **kwargs):
        return SimpleNamespace(returncode=125, stdout="", stderr='Error: no such object: "radiance"')

    monkeypatch.setattr(container_module, "run_cmd", runner)
    assert container_module.container_exists("radiance") is False
