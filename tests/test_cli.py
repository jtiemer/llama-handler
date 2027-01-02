"""Tests for CLI argparse tree, target aliases, global flag placement, and capabilities."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from llama_handler import cli
from llama_handler.cli import build_parser, cmd_capabilities, containers, helpers, models
from llama_handler.common import parse_env_port, resolve_target


def test_target_aliases():
    assert resolve_target("rocm") == "llama-rocm"
    assert resolve_target("vulkan") == "llama-vulkan"
    assert resolve_target("llama-rocm") == "llama-rocm"
    assert resolve_target("llama-vulkan") == "llama-vulkan"
    assert resolve_target("radiance") == "radiance"


def test_global_flags_before_and_after_subcommand():
    parser = build_parser()
    a1 = parser.parse_args(["--port", "9090", "use", "radiance", "--parallel", "4"])
    assert a1.port == 9090
    assert a1.target == "radiance"
    assert a1.parallel == 4

    a2 = parser.parse_args(["use", "llama-vulkan", "--port", "9091", "--hardware-profile", "strix-halo"])
    assert a2.port == 9091
    assert a2.target == "llama-vulkan"
    assert a2.hardware_profile == "strix-halo"


def test_capabilities_lists_all_targets_and_commands(capsys):
    parser = build_parser()
    args = parser.parse_args(["capabilities"])
    cmd_capabilities(args)
    out = capsys.readouterr().out
    assert "llama-rocm" in out
    assert "llama-vulkan" in out
    assert "radiance" in out
    assert "use (switch)" in out
    assert "hardware (hw)" in out
    assert "parallel" in out
    assert "config" in out


def test_update_replays_absolute_podman_and_warns_ignored_flags(monkeypatch, capsys):
    from llama_handler.engines import BusyReport
    from llama_handler.images import ImagePullResult

    executed: list[list[str]] = []
    saved_cmd = ["/usr/bin/podman", "run", "-d", "--name", "llama-rocm", "img"]

    monkeypatch.setattr(
        containers,
        "container_info",
        lambda name: {
            "State": {"Running": True},
            "ImageName": "img",
            "Config": {"CreateCommand": saved_cmd},
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostPort": "8080"}]}},
        },
    )
    monkeypatch.setattr(containers, "_maybe_load_config", lambda args, required=False: None)
    monkeypatch.setattr(containers, "check_engine_busy", lambda *a, **kw: BusyReport(False, 0, 0))
    monkeypatch.setattr(
        containers,
        "pull_image_with_version_tag",
        lambda rt, image: ImagePullResult(
            image=image, before_id="sha256:old", after_id="sha256:new", version_tag="server-rocm-b5432"
        ),
    )
    monkeypatch.setattr(containers, "stop_other_running_targets", lambda *a, **kw: None)
    monkeypatch.setattr(containers, "wait_for_port_free", lambda *a, **kw: None)
    monkeypatch.setattr(containers, "run_cmd", lambda cmd, **kw: executed.append(list(cmd)))
    monkeypatch.setattr(containers, "wait_for_server", lambda *a, **kw: True)

    parser = build_parser()
    args = parser.parse_args(["update", "llama-rocm", "--lan", "--models-max", "2", "--restart"])
    cli.cmd_update(args)

    captured = capsys.readouterr()
    # Replayed saved CreateCommand starting with /usr/bin/podman (with updated image ref)
    assert any(cmd[:4] == ["/usr/bin/podman", "run", "-d", "--name"] for cmd in executed)
    # Warned about ignored rebuild-only flags with --reset-args hint
    assert "ignoring rebuild-only flag(s)" in captured.err
    assert "--lan" in captured.err
    assert "--models-max" in captured.err
    assert "--restart" in captured.err
    assert "--reset-args" in captured.err


def test_update_replay_silent_when_no_rebuild_flags(monkeypatch, capsys):
    from llama_handler.engines import BusyReport
    from llama_handler.images import ImagePullResult

    saved_cmd = ["/usr/bin/podman", "run", "-d", "--name", "llama-rocm", "img"]

    monkeypatch.setattr(
        containers,
        "container_info",
        lambda name: {
            "State": {"Running": True},
            "ImageName": "img",
            "Config": {"CreateCommand": saved_cmd},
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostPort": "8080"}]}},
        },
    )
    monkeypatch.setattr(containers, "_maybe_load_config", lambda args, required=False: None)
    monkeypatch.setattr(containers, "check_engine_busy", lambda *a, **kw: BusyReport(False, 0, 0))
    monkeypatch.setattr(
        containers,
        "pull_image_with_version_tag",
        lambda rt, image: ImagePullResult(image=image, before_id="sha256:old", after_id="sha256:new"),
    )
    monkeypatch.setattr(containers, "stop_other_running_targets", lambda *a, **kw: None)
    monkeypatch.setattr(containers, "wait_for_port_free", lambda *a, **kw: None)
    monkeypatch.setattr(containers, "run_cmd", lambda cmd, **kw: None)
    monkeypatch.setattr(containers, "wait_for_server", lambda *a, **kw: True)

    parser = build_parser()
    args = parser.parse_args(["update", "llama-rocm"])
    cli.cmd_update(args)

    assert "ignoring rebuild-only flag(s)" not in capsys.readouterr().err


def test_update_preserves_stopped_and_not_created_states_without_disrupting_siblings(monkeypatch, capsys):
    from llama_handler.images import ImagePullResult

    executed: list[list[str]] = []
    siblings_stopped: list[str] = []
    health_checked: list[str] = []
    pulled: list[str] = []

    monkeypatch.setattr(containers, "get_runtime", lambda: "podman")
    monkeypatch.setattr(containers, "_maybe_load_config", lambda args, required=False: None)
    monkeypatch.setattr(
        containers,
        "pull_image_with_version_tag",
        lambda rt, image: (
            pulled.append(image),
            ImagePullResult(
                image=image,
                before_id="sha256:old1",
                after_id="sha256:new2",
                version_tag="server-rocm-b5432",
                version_image="ghcr.io/ggml-org/llama.cpp:server-rocm-b5432",
                version_pulled=True,
            ),
        )[1],
    )
    monkeypatch.setattr(
        containers, "stop_other_running_targets", lambda *a, **kw: siblings_stopped.append("called")
    )
    monkeypatch.setattr(containers, "_wait_healthy_or_die", lambda *a, **kw: health_checked.append("called"))
    monkeypatch.setattr(containers, "find_running_targets", lambda *a, **kw: [])
    monkeypatch.setattr(containers, "run_cmd", lambda cmd, **kw: executed.append(list(cmd)))

    parser = build_parser()

    # 1. Not created: pulls image only, does NOT create/start or stop siblings
    monkeypatch.setattr(containers, "container_info", lambda name: None)
    cli.cmd_update(parser.parse_args(["update", "llama-rocm"]))
    out1 = capsys.readouterr().out
    assert len(pulled) == 1
    assert executed == []
    assert siblings_stopped == []
    assert health_checked == []
    assert "does not exist; not created" in out1

    # 2. Stopped container: recreates via `podman create` (stays stopped), no sibling stop / health gate
    saved_cmd = [
        "/usr/bin/podman",
        "run",
        "-d",
        "--name",
        "llama-rocm",
        "ghcr.io/ggml-org/llama.cpp:server-rocm",
        "--models-preset",
        "/root/.cache/huggingface/presets.ini",
    ]
    monkeypatch.setattr(
        containers,
        "container_info",
        lambda name: {
            "State": {"Running": False},
            "Image": "sha256:old1",
            "ImageName": "ghcr.io/ggml-org/llama.cpp:server-rocm",
            "Config": {"CreateCommand": saved_cmd},
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostPort": "8080"}]}},
        },
    )
    cli.cmd_update(
        parser.parse_args(["update", "llama-rocm", "--image", "ghcr.io/ggml-org/llama.cpp:server-rocm-b5432"])
    )
    out2 = capsys.readouterr().out
    assert siblings_stopped == []
    assert health_checked == []
    assert ["podman", "rm", "-f", "llama-rocm"] in executed
    assert [
        "/usr/bin/podman",
        "create",
        "--name",
        "llama-rocm",
        "ghcr.io/ggml-org/llama.cpp:server-rocm-b5432",
        "--models-preset",
        "/root/.cache/huggingface/presets.ini",
    ] in executed
    assert "in stopped state" in out2


def test_update_running_refuses_busy_skips_unchanged_and_honors_no_start(monkeypatch, capsys):
    from llama_handler.engines import BusyReport
    from llama_handler.images import ImagePullResult

    executed: list[list[str]] = []
    pulled: list[str] = []
    saved_cmd = [
        "/usr/bin/podman",
        "run",
        "-d",
        "--name",
        "llama-rocm",
        "ghcr.io/ggml-org/llama.cpp:server-rocm",
    ]

    monkeypatch.setattr(containers, "get_runtime", lambda: "podman")
    monkeypatch.setattr(containers, "_maybe_load_config", lambda args, required=False: None)
    monkeypatch.setattr(
        containers,
        "container_info",
        lambda name: {
            "State": {"Running": True},
            "Image": "sha256:same123",
            "ImageName": "ghcr.io/ggml-org/llama.cpp:server-rocm",
            "Config": {"CreateCommand": saved_cmd},
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostPort": "8080"}]}},
        },
    )
    monkeypatch.setattr(
        containers,
        "pull_image_with_version_tag",
        lambda rt, image: (
            pulled.append(image),
            ImagePullResult(image=image, before_id="sha256:same123", after_id="sha256:same123"),
        )[1],
    )
    monkeypatch.setattr(containers, "find_running_targets", lambda *a, **kw: [])
    monkeypatch.setattr(containers, "run_cmd", lambda cmd, **kw: executed.append(list(cmd)))

    parser = build_parser()

    # 1. Busy running container is refused before pulling or removing
    monkeypatch.setattr(
        containers, "check_engine_busy", lambda *a, **kw: BusyReport(True, 2, 0, ["m1: 2 active"])
    )
    with pytest.raises(SystemExit) as exc:
        cli.cmd_update(parser.parse_args(["update", "llama-rocm"]))
    assert exc.value.code == 1
    assert "refusing to update busy container" in capsys.readouterr().err
    assert pulled == []
    assert executed == []

    # 2. Idle running container with unchanged digest skips recreation cleanly
    monkeypatch.setattr(containers, "check_engine_busy", lambda *a, **kw: BusyReport(False, 0, 0))
    cli.cmd_update(parser.parse_args(["update", "llama-rocm"]))
    assert "already up to date" in capsys.readouterr().out
    assert executed == []

    # 3. Running container with --no-start stops, removes, and recreates stopped
    cli.cmd_update(parser.parse_args(["update", "llama-rocm", "--no-start"]))
    assert ["podman", "stop", "llama-rocm"] in executed
    assert ["podman", "rm", "-f", "llama-rocm"] in executed
    assert [
        "/usr/bin/podman",
        "create",
        "--name",
        "llama-rocm",
        "ghcr.io/ggml-org/llama.cpp:server-rocm",
    ] in executed


def test_parse_env_port_valid_and_invalid(monkeypatch, capsys):
    monkeypatch.delenv("LLAMA_HANDLER_PORT", raising=False)
    assert parse_env_port("LLAMA_HANDLER_PORT", 8080) == 8080

    monkeypatch.setenv("LLAMA_HANDLER_PORT", "9090")
    assert parse_env_port("LLAMA_HANDLER_PORT", 8080) == 9090

    for bad in ("abc", "", "0", "70000", "-5"):
        monkeypatch.setenv("LLAMA_HANDLER_PORT", bad)
        with pytest.raises(SystemExit) as exc:
            parse_env_port("LLAMA_HANDLER_PORT", 8080)
        assert exc.value.code == 1
        err = capsys.readouterr().err
        assert err.startswith("error: invalid LLAMA_HANDLER_PORT:")
        assert "Traceback" not in err


def test_invalid_port_env_cli_clean_error():
    env = dict(os.environ, LLAMA_HANDLER_PORT="abc")
    res = subprocess.run(
        [sys.executable, "-m", "llama_handler", "status"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 1
    assert "error: invalid LLAMA_HANDLER_PORT: 'abc'" in res.stderr
    assert "Traceback" not in res.stderr


def test_wait_healthy_or_die_fails_fast_when_container_exits(monkeypatch, capsys):
    import time

    from llama_handler import engines

    dumped: list[str] = []
    monkeypatch.setattr(engines, "try_api", lambda *a, **kw: None)
    monkeypatch.setattr(containers, "container_info", lambda name: {"State": {"Running": False}})
    monkeypatch.setattr(containers, "find_running_targets", lambda *a, **kw: [])
    monkeypatch.setattr(containers, "print_container_logs", lambda name, tail=30: dumped.append(name))

    t0 = time.monotonic()
    with pytest.raises(SystemExit) as exc:
        containers._wait_healthy_or_die("llama-vulkan", "127.0.0.1", 8080, timeout=30.0)
    elapsed = time.monotonic() - t0

    assert exc.value.code == 1
    assert elapsed < 2.0
    assert dumped == ["llama-vulkan"]
    assert "exited before becoming healthy" in capsys.readouterr().err


def test_cmd_restart_health_gates_published_port(monkeypatch):
    probed: list[tuple[str, str, int]] = []
    monkeypatch.setattr(containers, "get_runtime", lambda: "podman")
    monkeypatch.setattr(
        containers,
        "container_info",
        lambda name: {
            "State": {"Running": False},
            "NetworkSettings": {"Ports": {"8080/tcp": [{"HostPort": "9090"}]}},
        },
    )
    monkeypatch.setattr(containers, "_prepare_target_config", lambda *a, **kw: (None, None))
    monkeypatch.setattr(containers, "run_cmd", lambda cmd, **kw: None)
    monkeypatch.setattr(
        containers,
        "_wait_healthy_or_die",
        lambda name, host, port, timeout=30.0: probed.append((name, host, port)),
    )

    parser = build_parser()
    args = parser.parse_args(["restart", "llama-rocm"])
    cli.cmd_restart(args)
    assert probed == [("llama-rocm", "127.0.0.1", 9090)]


def test_first_run_memory_setup_prompts_once_and_persists(tmp_path: Path, monkeypatch):
    import yaml

    cfg_path = tmp_path / "models-config.yaml"
    monkeypatch.setattr(helpers, "_is_interactive_tty", lambda: True)
    answers = iter(["2.5", "16", "32"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))

    parser = build_parser()
    args = parser.parse_args(["config", "show", "--config", str(cfg_path)])
    helpers._ensure_first_run_memory_setup(args)
    assert cfg_path.is_file()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw["hardware"]["min_vram_free_mib"] == 2560
    assert raw["hardware"]["min_ram_free_mib"] == 16384
    assert raw["hardware"]["max_llm_ram_mib"] == 32768

    # Second invocation MUST NOT prompt again once configured
    monkeypatch.setattr(
        "builtins.input", lambda _: (_ for _ in ()).throw(AssertionError("should not prompt"))
    )
    helpers._ensure_first_run_memory_setup(args)


def test_config_init_and_memory_cli_flags(tmp_path: Path):
    import yaml

    cfg_path = tmp_path / "models-config.yaml"
    parser = build_parser()
    args = parser.parse_args(
        [
            "config",
            "init",
            "--config",
            str(cfg_path),
            "--min-vram-gb",
            "2",
            "--min-ram-free-gb",
            "16",
            "--max-llm-ram-gb",
            "32",
        ]
    )
    cli.cmd_config(args)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw["hardware"]["min_vram_free_mib"] == 2048
    assert raw["hardware"]["min_ram_free_mib"] == 16384
    assert raw["hardware"]["max_llm_ram_mib"] == 32768

    args2 = parser.parse_args(["config", "memory", "--config", str(cfg_path), "--max-llm-ram-gb", "0"])
    cli.cmd_config(args2)
    raw2 = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw2["hardware"]["max_llm_ram_mib"] is None


def test_health_timeout_defaults_cli_and_env_validation(monkeypatch, capsys):
    from llama_handler.common import parse_env_positive_float

    parser = build_parser()
    monkeypatch.setattr(helpers, "DEFAULT_HEALTH_TIMEOUT", None)
    assert helpers._health_timeout_for("llama-vulkan", parser.parse_args(["use", "vulkan"])) == 30.0
    assert helpers._health_timeout_for("radiance", parser.parse_args(["use", "radiance"])) == 45.0
    assert (
        helpers._health_timeout_for(
            "radiance", parser.parse_args(["use", "radiance", "--health-timeout", "20"])
        )
        == 20.0
    )

    monkeypatch.setattr(helpers, "DEFAULT_HEALTH_TIMEOUT", 15.0)
    assert helpers._health_timeout_for("radiance", parser.parse_args(["restart", "radiance"])) == 15.0

    monkeypatch.setenv("LLAMA_HANDLER_HEALTH_TIMEOUT", "12.5")
    assert parse_env_positive_float("LLAMA_HANDLER_HEALTH_TIMEOUT", None) == 12.5
    monkeypatch.setenv("LLAMA_HANDLER_HEALTH_TIMEOUT", "0")
    with pytest.raises(SystemExit) as exc:
        parse_env_positive_float("LLAMA_HANDLER_HEALTH_TIMEOUT", None)
    assert exc.value.code == 1
    assert "invalid LLAMA_HANDLER_HEALTH_TIMEOUT" in capsys.readouterr().err


def test_cmd_stop_refuses_busy_and_cmd_reload_detects_missing_model(monkeypatch, capsys):
    from llama_handler.engines import BusyReport, ModelInfo

    stopped: list[list[str]] = []
    monkeypatch.setattr(containers, "get_runtime", lambda: "podman")
    monkeypatch.setattr(
        containers,
        "container_info",
        lambda name: {"State": {"Running": True}, "NetworkSettings": {"Ports": {}}},
    )
    monkeypatch.setattr(
        containers, "check_engine_busy", lambda h, p, e: BusyReport(True, 1, 0, ["m1: 1 active"])
    )
    monkeypatch.setattr(containers, "find_running_targets", lambda *a, **kw: [])
    monkeypatch.setattr(containers, "run_cmd", lambda cmd, **kw: stopped.append(list(cmd)))

    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        cli.cmd_stop(parser.parse_args(["stop", "llama-rocm"]))
    assert exc.value.code == 1
    assert "refusing to stop busy container" in capsys.readouterr().err
    assert stopped == []

    cli.cmd_stop(parser.parse_args(["stop", "llama-rocm", "--force"]))
    assert stopped == [["podman", "stop", "llama-rocm"]]

    # Reload cycle detects model removed from presets.ini after reload (F12)
    monkeypatch.setattr(models, "_require_live_engine", lambda args: (8080, "llama"))
    monkeypatch.setattr(models, "_prepare_target_config", lambda *a, **kw: (None, None))
    monkeypatch.setattr(models, "unload_model", lambda *a, **kw: "unloaded")
    calls = iter(
        [
            [{"id": "gone-model", "status": {"value": "loaded"}}],
            [{"id": "other-model", "status": {"value": "unloaded"}}],
        ]
    )
    monkeypatch.setattr(models, "fetch_models_raw", lambda *a, **kw: next(calls))
    monkeypatch.setattr(
        models,
        "normalize_models",
        lambda raw, eng: [ModelInfo(id=m["id"], status=m["status"]["value"], engine=eng) for m in raw],
    )
    with pytest.raises(SystemExit) as exc2:
        cli.cmd_reload(parser.parse_args(["reload", "gone-model"]))
    assert exc2.value.code == 1
    assert "no longer listed after reload" in capsys.readouterr().err


def test_cmd_parallel_radiance_live_and_use_already_running(monkeypatch):
    updated: list[tuple[str, int, int, str | None]] = []
    monkeypatch.setattr(models, "preflight_port_and_engine", lambda h, p: (8080, "radiance"))
    monkeypatch.setattr(
        models,
        "set_radiance_parallel",
        lambda h, p, count, model_id=None: (
            updated.append((h, p, count, model_id)),
            {"max_in_flight": count},
        )[1],
    )
    monkeypatch.setattr(
        containers,
        "set_radiance_parallel",
        lambda h, p, count, model_id=None: (
            updated.append((h, p, count, model_id)),
            {"max_in_flight": count},
        )[1],
    )
    parser = build_parser()
    cli.cmd_parallel(parser.parse_args(["parallel", "6"]))
    assert updated == [("127.0.0.1", 8080, 6, None)]

    # `use radiance --parallel 5` when already running applies live without restart
    monkeypatch.setattr(containers, "_ensure_first_run_memory_setup", lambda args: None)
    monkeypatch.setattr(containers, "_prepare_target_config", lambda *a, **kw: (None, None))
    monkeypatch.setattr(
        containers,
        "container_info",
        lambda name: {"State": {"Running": True}, "Config": {"Labels": {"llama-handler.port": "8080"}}},
    )
    cli.cmd_use(parser.parse_args(["use", "radiance", "--parallel", "5"]))
    assert updated[-1] == ("127.0.0.1", 8080, 5, None)


def test_metrics_missing_pyarrow_clean_error(monkeypatch, capsys):
    import builtins

    from llama_handler import metrics

    real_import = builtins.__import__

    def block_pyarrow(name, *a, **kw):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("no pyarrow")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", block_pyarrow)
    with pytest.raises(SystemExit) as exc:
        metrics._require_pyarrow()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "llama-handler[metrics]" in err
    assert "python-pyarrow" in err


def test_config_import_webui_cli(tmp_path: Path, capsys):
    import json

    import yaml

    cfg_path = tmp_path / "models-config.yaml"
    webui_out = tmp_path / "generated" / "llama-webui.json"
    cfg_path.write_text(
        f"version: 1\npaths:\n  llama_webui_config: {webui_out}\nllama:\n  defaults:\n    ctx-size: 8192\n",
        encoding="utf-8",
    )
    exported = tmp_path / "ui-settings.json"
    exported.write_text(json.dumps({"theme": "dark", "systemMessage": "be concise"}), encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(["config", "import-webui", str(exported), "--config", str(cfg_path)])
    cli.cmd_config(args)

    out = capsys.readouterr().out
    assert "Imported 2 Web UI setting(s)" in out
    assert webui_out.is_file()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw["llama"]["webui"] == {"theme": "dark", "systemMessage": "be concise"}
    assert json.loads(webui_out.read_text(encoding="utf-8")) == {
        "theme": "dark",
        "systemMessage": "be concise",
    }


def test_cmd_open_uses_isolated_origin_and_no_webui_flag(monkeypatch, capsys):
    from llama_handler.cli import hardware_cmd

    opened: list[str] = []
    monkeypatch.setattr(hardware_cmd, "preflight_port_and_engine", lambda h, p: (8080, "radiance"))
    monkeypatch.setattr(hardware_cmd.webbrowser, "open", lambda url: opened.append(url) or True)

    parser = build_parser()
    cli.cmd_open(parser.parse_args(["open", "--print"]))
    assert "http://localhost:8080/" in capsys.readouterr().out
    assert opened == []

    cli.cmd_open(parser.parse_args(["ui"]))
    assert opened == ["http://localhost:8080/"]

    monkeypatch.setattr(hardware_cmd, "preflight_port_and_engine", lambda h, p: (8080, "llama"))
    cli.cmd_open(parser.parse_args(["open"]))
    assert opened[-1] == "http://127.0.0.1:8080/"

    upd_args = parser.parse_args(["update", "llama-rocm", "--no-webui"])
    assert "--no-webui" in containers._ignored_update_replay_flags(upd_args)


def test_package_version_matches_pyproject():
    import re

    from llama_handler import __version__

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.MULTILINE)
    assert match is not None
    assert __version__ == match.group(1)


def _write_mixed_cache_config(tmp_path: Path, *, cache_gguf: bool = True, cache_rad: bool = False):
    import yaml

    hf_cache = tmp_path / "hf"
    rad_cfg = tmp_path / "generated" / "radiance.yaml"
    cfg_path = tmp_path / "models-config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "hardware": {
                    "profile": "r9700",
                    "parallel": 4,
                    "min_vram_free_mib": 2048,
                    "min_ram_free_mib": 16384,
                    "max_llm_ram_mib": 32768,
                },
                "paths": {
                    "hf_cache": str(hf_cache),
                    "presets_file": "presets.ini",
                    "radiance_config": str(rad_cfg),
                },
                "models": {
                    "m-gguf": {
                        "engines": ["llama-rocm", "llama-vulkan"],
                        "llama": {
                            "preset_name": "org/Test-GGUF:Q4_K_M",
                            "hf-repo": "org/Test-GGUF:Q4_K_M",
                        },
                    },
                    "m-rad": {
                        "engines": ["radiance"],
                        "radiance": {
                            "id": "test-rad",
                            "model": "hf:org/Test-Rad:model.rad",
                        },
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    if cache_gguf:
        snap = hf_cache / "hub" / "models--org--Test-GGUF" / "snapshots" / "d1" / "Q4_K_M"
        snap.mkdir(parents=True, exist_ok=True)
        (hf_cache / "hub" / "models--org--Test-GGUF" / "refs").mkdir(parents=True, exist_ok=True)
        (hf_cache / "hub" / "models--org--Test-GGUF" / "refs" / "main").write_text("d1\n")
        (snap / "model-Q4_K_M.gguf").write_bytes(b"GGUF")
    if cache_rad:
        snap = hf_cache / "hub" / "models--org--Test-Rad" / "snapshots" / "r1"
        snap.mkdir(parents=True, exist_ok=True)
        (hf_cache / "hub" / "models--org--Test-Rad" / "refs").mkdir(parents=True, exist_ok=True)
        (hf_cache / "hub" / "models--org--Test-Rad" / "refs" / "main").write_text("r1\n")
        (snap / "model.rad").write_bytes(b"RAD2")
    return cfg_path, hf_cache, rad_cfg


def test_missing_model_interactive_all_four_branches(tmp_path: Path, monkeypatch, capsys):
    from llama_handler.config import load_master_config
    from llama_handler.hf import DownloadJob

    cfg_path, hf_cache, _ = _write_mixed_cache_config(tmp_path, cache_gguf=True, cache_rad=False)
    cfg = load_master_config(cfg_path)
    parser = build_parser()
    args = parser.parse_args(["use", "radiance", "--config", str(cfg_path), "--hf-cache", str(hf_cache)])

    dl_calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_managed_dl(repo, cache, *, include=None, **kw):
        inc = tuple(include or ())
        dl_calls.append((repo, inc))
        return DownloadJob(
            pid=7777,
            repo=repo,
            include=inc,
            revision=None,
            log_path=cache / "org--Test-Rad.download.log",
            state_path=cache / ".llama-handler-downloads" / "org--Test-Rad.json",
            status="running",
            started_at="2026-12-21T00:00:00Z",
        )

    monkeypatch.setattr(helpers, "start_managed_hf_download", fake_managed_dl)
    monkeypatch.setattr(helpers, "find_active_download", lambda *a, **kw: None)

    # 1. Download=yes, Alternative=yes (pick option 1: llama-rocm)
    ans1 = iter(["y", "1"])
    res1 = helpers.handle_missing_models_for_target("radiance", cfg, args, input_fn=lambda _: next(ans1))
    assert res1.action == "switch_target"
    assert res1.target == "llama-rocm"
    assert len(res1.downloads_started) == 1
    assert dl_calls[-1] == ("org/Test-Rad", ("model.rad", "*/model.rad"))

    # 2. Download=yes, Alternative=no -> keeps download running, exits cleanly
    ans2 = iter(["y", ""])
    res2 = helpers.handle_missing_models_for_target("radiance", cfg, args, input_fn=lambda _: next(ans2))
    assert res2.action == "exit_clean"
    assert len(res2.downloads_started) == 1
    assert "will continue" in capsys.readouterr().out

    # 3. Download=no, Alternative=yes -> no download spawned, switches to llama-rocm
    dl_before = len(dl_calls)
    ans3 = iter(["n", "1"])
    res3 = helpers.handle_missing_models_for_target("radiance", cfg, args, input_fn=lambda _: next(ans3))
    assert res3.action == "switch_target"
    assert res3.target == "llama-rocm"
    assert len(dl_calls) == dl_before

    # 4. Download=no, Alternative=no -> exits gracefully without starting anything
    ans4 = iter(["n", "n"])
    res4 = helpers.handle_missing_models_for_target("radiance", cfg, args, input_fn=lambda _: next(ans4))
    assert res4.action == "exit_clean"
    assert len(dl_calls) == dl_before
    assert "Exiting without starting 'radiance'" in capsys.readouterr().out


def test_use_missing_model_exits_cleanly_without_stopping_siblings(tmp_path: Path, monkeypatch):
    cfg_path, hf_cache, _ = _write_mixed_cache_config(tmp_path, cache_gguf=True, cache_rad=False)
    stopped: list[str] = []
    started: list[list[str]] = []

    monkeypatch.setattr(helpers, "_is_interactive_tty", lambda: False)
    monkeypatch.setattr(containers, "container_info", lambda name: None)
    monkeypatch.setattr(containers, "stop_other_running_targets", lambda *a, **kw: stopped.append("stopped"))
    monkeypatch.setattr(containers, "run_cmd", lambda cmd, **kw: started.append(list(cmd)))

    parser = build_parser()
    args = parser.parse_args(["use", "radiance", "--config", str(cfg_path), "--hf-cache", str(hf_cache)])
    cli.cmd_use(args)

    # Zero cached radiance models + non-interactive -> exits gracefully without touching containers
    assert stopped == []
    assert started == []


def test_config_render_omits_missing_and_optional_download_missing(tmp_path: Path, monkeypatch, capsys):
    import yaml

    from llama_handler.hf import DownloadJob

    cfg_path, hf_cache, rad_cfg = _write_mixed_cache_config(tmp_path, cache_gguf=True, cache_rad=False)
    dl_calls: list[str] = []

    def fake_managed_dl(repo, cache, *, include=None, **kw):
        dl_calls.append(repo)
        return DownloadJob(
            pid=8888,
            repo=repo,
            include=tuple(include or ()),
            revision=None,
            log_path=cache / "dl.log",
            state_path=cache / "dl.json",
            status="running",
            started_at="2026-12-21T00:00:00Z",
        )

    monkeypatch.setattr(helpers, "start_managed_hf_download", fake_managed_dl)
    monkeypatch.setattr(helpers, "_is_interactive_tty", lambda: False)

    parser = build_parser()
    # Default `config render`: warns and omits uncached model, NEVER auto-downloads
    cli.cmd_config(
        parser.parse_args(
            ["config", "render", "--config", str(cfg_path), "--hf-cache", str(hf_cache), "--force"]
        )
    )
    captured = capsys.readouterr()
    assert dl_calls == []
    assert "omitting uncached radiance model 'test-rad'" in captured.err
    assert yaml.safe_load(rad_cfg.read_text(encoding="utf-8"))["models"] == {}

    # With `--download-missing`: starts background download while keeping radiance.yaml clean until done
    cli.cmd_config(
        parser.parse_args(
            [
                "config",
                "render",
                "--config",
                str(cfg_path),
                "--hf-cache",
                str(hf_cache),
                "--force",
                "--download-missing",
            ]
        )
    )
    assert dl_calls == ["org/Test-Rad"]
    assert yaml.safe_load(rad_cfg.read_text(encoding="utf-8"))["models"] == {}


def test_cmd_load_missing_model_offers_download_and_live_alternative(tmp_path: Path, monkeypatch):
    from llama_handler.engines import ModelInfo
    from llama_handler.hf import DownloadJob

    cfg_path, hf_cache, _ = _write_mixed_cache_config(tmp_path, cache_gguf=True, cache_rad=False)
    loaded: list[str] = []
    dl_calls: list[str] = []

    monkeypatch.setattr(models, "_require_live_engine", lambda args: (8080, "radiance"))
    monkeypatch.setattr(models, "fetch_models_raw", lambda *a, **kw: [{"id": "cached-alt", "state": "cold"}])
    monkeypatch.setattr(
        models,
        "normalize_models",
        lambda raw, eng: [ModelInfo(id=m["id"], status=m["state"], engine=eng) for m in raw],
    )
    monkeypatch.setattr(
        models,
        "load_model",
        lambda h, p, eng, mid, **kw: (loaded.append(mid), "resident")[1],
    )
    monkeypatch.setattr(helpers, "_is_interactive_tty", lambda: True)
    monkeypatch.setattr(helpers, "find_active_download", lambda *a, **kw: None)
    monkeypatch.setattr(
        helpers,
        "start_managed_hf_download",
        lambda repo, cache, **kw: (
            dl_calls.append(repo),
            DownloadJob(
                pid=9191,
                repo=repo,
                include=(),
                revision=None,
                log_path=cache / "dl.log",
                state_path=cache / "dl.json",
                status="running",
                started_at="2026-12-21T00:00:00Z",
            ),
        )[1],
    )

    # User asks to load uncached `test-rad`, answers y to download, 1 to load `cached-alt` instead
    answers = iter(["y", "1"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))

    parser = build_parser()
    args = parser.parse_args(["load", "test-rad", "--config", str(cfg_path), "--hf-cache", str(hf_cache)])
    cli.cmd_load(args)

    assert dl_calls == ["org/Test-Rad"]
    assert loaded == ["cached-alt"]


def test_status_displays_active_background_downloads(tmp_path: Path, monkeypatch, capsys):
    from llama_handler.cli import hardware_cmd
    from llama_handler.hf import DownloadJob

    monkeypatch.setattr(hardware_cmd, "get_runtime", lambda: "podman")
    monkeypatch.setattr(hardware_cmd, "container_info", lambda name: None)
    monkeypatch.setattr(hardware_cmd, "preflight_port_and_engine", lambda h, p: (8080, None))
    monkeypatch.setattr(
        hardware_cmd,
        "list_active_downloads",
        lambda cache: [
            DownloadJob(
                pid=4321,
                repo="org/Test-Rad",
                include=("model.rad",),
                revision=None,
                log_path=cache / "org--Test-Rad.download.log",
                state_path=cache / "org--Test-Rad.json",
                status="running",
                started_at="2026-12-21T00:00:00Z",
            )
        ],
    )

    parser = build_parser()
    cli.cmd_status(parser.parse_args(["status", "--hf-cache", str(tmp_path)]))
    out = capsys.readouterr().out
    assert "Background HF downloads (1 active):" in out
    assert "PID 4321" in out
    assert "org/Test-Rad" in out
