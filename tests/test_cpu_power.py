"""Unit tests for dynamic CPU governor/EPP switching tied to container lifecycle."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_handler.cli import containers as cli_containers
from llama_handler.config import parse_cpu_performance_mode
from llama_handler.cpu_power import (
    activate_cpu_performance,
    read_saved_cpu_power_state,
    restore_cpu_performance,
)


def _setup_sysfs_epp(cpu_root: Path, initial: str = "balance_performance", count: int = 2) -> list[Path]:
    files: list[Path] = []
    for idx in range(count):
        cdir = cpu_root / f"cpu{idx}" / "cpufreq"
        cdir.mkdir(parents=True)
        (cdir / "energy_performance_available_preferences").write_text(
            "default performance balance_performance balance_power power\n", encoding="utf-8"
        )
        p = cdir / "energy_performance_preference"
        p.write_text(f"{initial}\n", encoding="utf-8")
        files.append(p)
    return files


def _setup_sysfs_gov(cpu_root: Path, initial: str = "powersave", count: int = 2) -> list[Path]:
    files: list[Path] = []
    for idx in range(count):
        cdir = cpu_root / f"cpu{idx}" / "cpufreq"
        cdir.mkdir(parents=True)
        (cdir / "scaling_available_governors").write_text("performance powersave\n", encoding="utf-8")
        p = cdir / "scaling_governor"
        p.write_text(f"{initial}\n", encoding="utf-8")
        files.append(p)
    return files


def test_sysfs_epp_activate_idempotent_and_restore(tmp_path: Path):
    cpu_root = tmp_path / "cpu"
    state_path = tmp_path / "state.json"
    epp_files = _setup_sysfs_epp(cpu_root, initial="balance_performance")

    # 1. First activation switches all CPUs and saves previous value.
    res = activate_cpu_performance("auto", state_path=state_path, cpu_root=cpu_root)
    assert res.changed is True
    assert res.backend == "sysfs-epp"
    assert res.previous == "balance_performance"
    assert res.current == "performance"
    assert all(p.read_text(encoding="utf-8").strip() == "performance" for p in epp_files)
    assert read_saved_cpu_power_state(state_path) == {
        "backend": "sysfs-epp",
        "previous": "balance_performance",
        "applied": "performance",
    }

    # 2. Second activation (e.g. engine switch or restart) preserves original previous value.
    res2 = activate_cpu_performance("auto", state_path=state_path, cpu_root=cpu_root)
    assert res2.changed is False
    assert res2.previous == "balance_performance"
    saved = read_saved_cpu_power_state(state_path)
    assert saved is not None and saved["previous"] == "balance_performance"

    # 3. Restore skipped while another managed container is still running.
    res_busy = restore_cpu_performance(other_running=True, state_path=state_path, cpu_root=cpu_root)
    assert res_busy.changed is False
    assert all(p.read_text(encoding="utf-8").strip() == "performance" for p in epp_files)
    assert state_path.is_file()

    # 4. Restore when last container stops reverts EPP and cleans up state file.
    res_rest = restore_cpu_performance(other_running=False, state_path=state_path, cpu_root=cpu_root)
    assert res_rest.changed is True
    assert res_rest.backend == "sysfs-epp"
    assert res_rest.current == "balance_performance"
    assert all(p.read_text(encoding="utf-8").strip() == "balance_performance" for p in epp_files)
    assert not state_path.exists()


def test_sysfs_governor_fallback_and_manual_performance_preserved(tmp_path: Path):
    cpu_root = tmp_path / "cpu"
    state_path = tmp_path / "state.json"
    gov_files = _setup_sysfs_gov(cpu_root, initial="powersave")

    res = activate_cpu_performance("on", state_path=state_path, cpu_root=cpu_root)
    assert res.changed is True
    assert res.backend == "sysfs-governor"
    assert all(p.read_text(encoding="utf-8").strip() == "performance" for p in gov_files)

    rest = restore_cpu_performance(state_path=state_path, cpu_root=cpu_root)
    assert rest.changed is True
    assert all(p.read_text(encoding="utf-8").strip() == "powersave" for p in gov_files)

    # When the user already set `performance` manually, do not save state or clobber it on stop.
    for p in gov_files:
        p.write_text("performance\n", encoding="utf-8")
    res_manual = activate_cpu_performance("auto", state_path=state_path, cpu_root=cpu_root)
    assert res_manual.changed is False
    assert not state_path.exists()
    res_stop = restore_cpu_performance(state_path=state_path, cpu_root=cpu_root)
    assert res_stop.changed is False
    assert all(p.read_text(encoding="utf-8").strip() == "performance" for p in gov_files)


def test_powerprofilesctl_and_tuned_backends(tmp_path: Path, monkeypatch):
    empty_cpu = tmp_path / "empty_cpu"
    state_path = tmp_path / "state.json"

    # powerprofilesctl backend
    ppd_calls: list[list[str]] = []

    def fake_which_ppd(name: str) -> str | None:
        return "/usr/bin/powerprofilesctl" if name == "powerprofilesctl" else None

    def fake_run_ppd(cmd: list[str], **kwargs) -> SimpleNamespace:
        ppd_calls.append(list(cmd))
        if cmd[-1] == "get":
            return SimpleNamespace(returncode=0, stdout="balanced\n")
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr("llama_handler.cpu_power.shutil.which", fake_which_ppd)
    monkeypatch.setattr("llama_handler.cpu_power.subprocess.run", fake_run_ppd)

    res = activate_cpu_performance("auto", state_path=state_path, cpu_root=empty_cpu)
    assert res.changed is True
    assert res.backend == "powerprofilesctl"
    assert res.previous == "balanced"
    assert ppd_calls[-1] == ["/usr/bin/powerprofilesctl", "set", "performance"]

    rest = restore_cpu_performance(state_path=state_path, cpu_root=empty_cpu)
    assert rest.changed is True
    assert ppd_calls[-1] == ["/usr/bin/powerprofilesctl", "set", "balanced"]

    # tuned-adm backend
    tuned_calls: list[list[str]] = []

    def fake_which_tuned(name: str) -> str | None:
        return "/usr/bin/tuned-adm" if name == "tuned-adm" else None

    def fake_run_tuned(cmd: list[str], **kwargs) -> SimpleNamespace:
        tuned_calls.append(list(cmd))
        if cmd[-1] == "active":
            return SimpleNamespace(returncode=0, stdout="Current active profile: balanced\n")
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr("llama_handler.cpu_power.shutil.which", fake_which_tuned)
    monkeypatch.setattr("llama_handler.cpu_power.subprocess.run", fake_run_tuned)

    res_t = activate_cpu_performance("auto", state_path=state_path, cpu_root=empty_cpu)
    assert res_t.changed is True
    assert res_t.backend == "tuned-adm"
    assert res_t.current == "throughput-performance"
    assert tuned_calls[-1] == ["/usr/bin/tuned-adm", "profile", "throughput-performance"]

    rest_t = restore_cpu_performance(state_path=state_path, cpu_root=empty_cpu)
    assert rest_t.changed is True
    assert tuned_calls[-1] == ["/usr/bin/tuned-adm", "profile", "balanced"]


def test_modes_off_auto_on_when_unprivileged(tmp_path: Path, monkeypatch):
    empty_cpu = tmp_path / "empty_cpu"
    state_path = tmp_path / "state.json"
    monkeypatch.setattr("llama_handler.cpu_power.shutil.which", lambda _n: None)

    r_off = activate_cpu_performance("off", state_path=state_path, cpu_root=empty_cpu)
    assert r_off.changed is False and r_off.note is None

    r_auto = activate_cpu_performance("auto", state_path=state_path, cpu_root=empty_cpu)
    assert r_auto.changed is False and r_auto.note is None

    r_on = activate_cpu_performance("on", state_path=state_path, cpu_root=empty_cpu)
    assert r_on.changed is False
    assert r_on.note is not None and "tmpfiles.d" in r_on.note


def test_parse_cpu_performance_mode():
    assert parse_cpu_performance_mode({}) == "auto"
    assert parse_cpu_performance_mode({"hardware": {"cpu_performance_mode": True}}) == "on"
    assert parse_cpu_performance_mode({"hardware": {"cpu_performance_mode": False}}) == "off"
    assert parse_cpu_performance_mode({"hardware": {"cpu_performance_mode": "auto"}}) == "auto"
    assert parse_cpu_performance_mode({"hardware": {"cpu_performance_mode": "on"}}) == "on"
    assert parse_cpu_performance_mode({"hardware": {"cpu_performance_mode": "off"}}) == "off"
    with pytest.raises(SystemExit):
        parse_cpu_performance_mode({"hardware": {"cpu_performance_mode": "turbo"}})


def test_container_start_and_stop_trigger_cpu_perf_hooks(tmp_path: Path, monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(cli_containers, "_ensure_first_run_memory_setup", lambda _a: None)
    monkeypatch.setattr(
        cli_containers,
        "container_info",
        lambda _n: {"State": {"Running": False}, "NetworkSettings": {"Ports": {}}},
    )
    monkeypatch.setattr(
        cli_containers,
        "_prepare_target_config",
        lambda _t, _a, **_kw: (None, tmp_path / "presets.ini"),
    )
    monkeypatch.setattr(cli_containers, "stop_other_running_targets", lambda *a, **kw: None)
    monkeypatch.setattr(cli_containers, "wait_for_port_free", lambda *a, **kw: None)
    monkeypatch.setattr(cli_containers, "get_runtime", lambda: "podman")
    monkeypatch.setattr(cli_containers, "run_cmd", lambda cmd, **kw: events.append(" ".join(cmd)))
    monkeypatch.setattr(cli_containers, "_wait_healthy_or_die", lambda *a, **kw: None)
    monkeypatch.setattr(
        cli_containers,
        "activate_cpu_performance",
        lambda mode, **kw: (events.append(f"cpu_on:{mode}"), SimpleNamespace(changed=False, note=None))[1],
    )
    monkeypatch.setattr(
        cli_containers,
        "restore_cpu_performance",
        lambda **kw: (events.append("cpu_off"), SimpleNamespace(changed=False, note=None))[1],
    )
    monkeypatch.setattr(cli_containers, "find_running_targets", lambda: [])

    args = argparse.Namespace(
        target="llama-vulkan",
        host="127.0.0.1",
        port=8080,
        force=True,
        dry_run=False,
        auto_create=True,
        model=None,
        health_timeout=10.0,
    )
    cli_containers.cmd_start(args)
    assert events == ["cpu_on:auto", "podman start llama-vulkan"]

    events.clear()
    cli_containers.cmd_stop(args)
    assert events == ["podman stop llama-vulkan", "cpu_off"]
