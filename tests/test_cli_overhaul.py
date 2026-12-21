"""Tests for CLI overhaul (#71): --version, grouped help, completion, manpage, --dry-run, --json."""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from llama_handler import cli, common, completion, container, engines, hardware, version
from llama_handler.cli import build_parser, containers, hardware_cmd, style


def test_format_version_release_post_release_dirty_and_fallback():
    # Exact release (clean)
    v_rel = version.VersionInfo(
        version="0.2.1",
        commit="964d15d",
        commits_since_tag=0,
        dirty=False,
        date="2026-12-14",
        base_tag="v0.2.1",
    )
    assert version.format_version(v_rel) == "llama-handler 0.2.1 (964d15d 2026-12-14)"

    # Exact release (dirty)
    v_rel_dirty = version.VersionInfo(
        version="0.2.1",
        commit="964d15d",
        commits_since_tag=0,
        dirty=True,
        date="2026-12-14",
        base_tag="v0.2.1",
    )
    assert version.format_version(v_rel_dirty) == "llama-handler 0.2.1 (964d15d --dirty 2026-12-14)"

    # 1 commit past release (singular)
    v_one = version.VersionInfo(
        version="0.2.1",
        commit="347fdd9",
        commits_since_tag=1,
        dirty=False,
        date="2026-12-21",
        base_tag="v0.2.1",
    )
    assert version.format_version(v_one) == "llama-handler 0.2.1 (347fdd9 +1 commit 2026-12-21)"

    # 3 commits past release (plural, clean & --dirty)
    v_three = version.VersionInfo(
        version="0.2.1",
        commit="347fdd9",
        commits_since_tag=3,
        dirty=False,
        date="2026-12-21",
        base_tag="v0.2.1",
    )
    assert version.format_version(v_three) == "llama-handler 0.2.1 (347fdd9 +3 commits 2026-12-21)"

    v_three_dirty = version.VersionInfo(
        version="0.2.1",
        commit="347fdd9",
        commits_since_tag=3,
        dirty=True,
        date="2026-12-21",
        base_tag="v0.2.1",
    )
    assert (
        version.format_version(v_three_dirty) == "llama-handler 0.2.1 (347fdd9 +3 commits --dirty 2026-12-21)"
    )

    # No git / no build metadata fallback
    assert version.format_version(version.VersionInfo(version="0.2.1")) == "llama-handler 0.2.1"


def test_get_version_info_live_git_repo_and_baked_fallback(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git_env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        "GIT_AUTHOR_DATE": "2026-12-14T12:00:00Z",
        "GIT_COMMITTER_DATE": "2026-12-14T12:00:00Z",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "a.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "tag", "v0.2.1"], cwd=repo, check=True)

    # Exact tag
    vi0 = version.get_version_info(repo_root=repo)
    assert vi0.version == "0.2.1"
    assert vi0.commits_since_tag == 0
    assert vi0.dirty is False
    assert vi0.date == "2026-12-14"
    assert vi0.commit is not None and len(vi0.commit) >= 7
    assert "+0" not in version.format_version(vi0)

    # 2 commits ahead + dirty working tree
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-qam", "c2"], cwd=repo, env=git_env, check=True)
    (repo / "a.txt").write_text("v3\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-qam", "c3"], cwd=repo, env=git_env, check=True)
    (repo / "a.txt").write_text("dirty\n", encoding="utf-8")

    vi2 = version.get_version_info(repo_root=repo)
    assert vi2.commits_since_tag == 2
    assert vi2.dirty is True
    formatted = version.format_version(vi2)
    assert f"({vi2.commit} +2 commits --dirty 2026-12-14)" in formatted

    # Fallback to baked _build_info when no git repo is present
    no_git = tmp_path / "no-git"
    no_git.mkdir()
    fake_mod = SimpleNamespace(
        VERSION="0.2.1",
        COMMIT="abc1234",
        COMMITS_SINCE_TAG=4,
        DIRTY=False,
        DATE="2026-12-20",
        BASE_TAG="v0.2.1",
    )
    monkeypatch.setattr(version.importlib, "import_module", lambda name: fake_mod)
    vi_baked = version.get_version_info(repo_root=no_git)
    assert version.format_version(vi_baked) == "llama-handler 0.2.1 (abc1234 +4 commits 2026-12-20)"


def test_grouped_help_grammar_and_typo_suggestions(capsys):
    help_text = build_parser().format_help()
    assert "llama-handler <action> [engine] [model] [options]" in help_text
    assert "lha           <action> [engine] [model] [options]" in help_text
    assert "Engine lifecycle:" in help_text
    assert "Model control:" in help_text
    assert "Inspection & telemetry:" in help_text
    assert "Config & shell:" in help_text

    # Subcommand typo suggestion (works across Python 3.10-3.13 SmartArgumentParser & Python 3.14+ argparse)
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["statu"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert ("Did you mean:" in err or "maybe you meant" in err) and "status" in err

    # Target typo suggestion
    with pytest.raises(SystemExit):
        common.resolve_target("radianc")
    assert "Did you mean: radiance?" in capsys.readouterr().err

    # Model typo suggestion
    live = [engines.ModelInfo(id="qwen4-35b-a3b-iq4r", status="cold", engine="radiance")]
    with pytest.raises(SystemExit):
        engines.resolve_model(live, "qwen4-35b-a3b-iq4")
    assert "Did you mean: qwen4-35b-a3b-iq4r?" in capsys.readouterr().err


def test_dynamic_completion_engine_filtered_models_and_live_hardware(tmp_path: Path):
    cfg = tmp_path / "models-config.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "models": {
                    "gguf-only": {
                        "engines": ["llama-rocm", "llama-vulkan"],
                        "llama": {"preset_name": "org/GGUF:Q4_K_M", "hf-repo": "org/GGUF:Q4_K_M"},
                    },
                    "rad-only": {
                        "engines": ["radiance"],
                        "radiance": {"id": "rad-model", "model": "hf:org/Rad:m.rad"},
                    },
                    "disabled-model": {
                        "enabled": False,
                        "engines": ["radiance"],
                        "radiance": {"id": "nope", "model": "hf:org/Nope:m.rad"},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # Engine-filtered model completion
    rad_cands = completion.complete_words(["lha", "use", "radiance", ""], 3, config_path=cfg)
    assert "rad-model" in rad_cands
    assert "gguf-only" not in rad_cands
    assert "nope" not in rad_cands

    llama_cands = completion.complete_words(["lha", "use", "rocm", ""], 3, config_path=cfg)
    assert "gguf-only" in llama_cands
    assert "org/GGUF:Q4_K_M" in llama_cands
    assert "rad-model" not in llama_cands

    # Hardware completion probes sysfs and ONLY returns locally present devices/profiles
    kfd = tmp_path / "kfd"
    node0 = kfd / "0"
    node0.mkdir(parents=True)
    (node0 / "properties").write_text("gfx_target_version 120001\n", encoding="utf-8")
    drm = tmp_path / "drm"
    (drm / "renderD128").mkdir(parents=True)
    (drm / "card0" / "device").mkdir(parents=True)
    (drm / "card0" / "device" / "uevent").write_text("PCI_ID=1002:7551\n", encoding="utf-8")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 65536000 kB\n", encoding="utf-8")

    gpu_cands = completion.complete_words(
        ["lha", "use", "llama-rocm", "--gpu", ""],
        4,
        config_path=cfg,
        kfd_root=kfd,
        drm_root=drm,
        meminfo=meminfo,
    )
    assert gpu_cands == ["0", "cpu"]  # No `apu` and no nonexistent GPU `1`!

    prof_cands = completion.complete_words(
        ["lha", "--hardware-profile", ""],
        2,
        config_path=cfg,
        kfd_root=kfd,
        drm_root=drm,
        meminfo=meminfo,
    )
    assert prof_cands == ["auto", "r9700", "generic"]  # No `strix-halo`!

    # Strix Halo sysfs exposes `apu` and `strix-halo`
    (node0 / "properties").write_text("gfx_target_version 110501\n", encoding="utf-8")
    (drm / "card0" / "device" / "uevent").write_text("PCI_ID=1002:1586\n", encoding="utf-8")
    apu_cands = completion.complete_words(
        ["lha", "use", "radiance", "--device", ""],
        4,
        config_path=cfg,
        kfd_root=kfd,
        drm_root=drm,
        meminfo=meminfo,
    )
    assert apu_cands == ["0", "apu", "cpu"]


def test_completion_scripts_install_and_fast_entrypoint(tmp_path: Path, monkeypatch):
    for sh in ("bash", "zsh", "fish"):
        script = completion.render_completion_script(sh)
        assert "llama-handler" in script
        assert "lha" in script
        assert "_complete" in script
    assert (
        "command -v lha >/dev/null 2>&1 || alias lha='llama-handler'"
        in completion.render_completion_script("bash")
    )
    assert "if not type -q lha" in completion.render_completion_script("fish")

    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    sh, dest, _ = completion.install_completion("fish", home=tmp_path)
    assert sh == "fish"
    assert dest == tmp_path / ".config" / "fish" / "completions" / "llama-handler.fish"
    assert dest.is_file()

    # Subprocess invocation of fast `_complete` entrypoint
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "llama_handler",
            "_complete",
            "--shell",
            "bash",
            "--cword",
            "1",
            "--",
            "lha",
            "st",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    lines = res.stdout.strip().splitlines()
    assert "start" in lines
    assert "status" in lines
    assert "stop" in lines


def test_manpage_covers_all_subcommands_and_env_vars():
    manpage = Path(__file__).resolve().parents[1] / "docs" / "man" / "llama-handler.1"
    assert manpage.is_file()
    text = manpage.read_text(encoding="utf-8")

    parser = build_parser()
    sub_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    for name in sub_action._name_parser_map:
        if name.startswith("_"):
            continue
        assert name in text, f"subcommand '{name}' missing from manpage {manpage}"

    for env_name, _, _ in common.ENV_VARS:
        assert env_name in text, f"env var '{env_name}' missing from manpage {manpage}"


def test_unified_gpu_device_flags_and_dry_run_and_json_outputs(tmp_path: Path, monkeypatch, capsys):
    # Unified --gpu / --device across llama-rocm, llama-vulkan, cpu, and radiance
    rocm_gpu = container.build_llama_create_cmd(
        "llama-rocm",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=[],
        runtime="podman",
        gpu_index="1",
    )
    assert "ROCR_VISIBLE_DEVICES=1" in rocm_gpu

    vk_gpu = container.build_llama_create_cmd(
        "llama-vulkan",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=[],
        runtime="podman",
        gpu_index="0",
    )
    assert "GGML_VK_VISIBLE_DEVICES=0" in vk_gpu

    cpu_cmd = container.build_llama_create_cmd(
        "llama-rocm",
        port=8080,
        hf_cache=tmp_path,
        preset_file="presets.ini",
        models_max=1,
        memory_margin=None,
        extra_args=[],
        runtime="podman",
        gpu_index="cpu",
    )
    assert "--device" not in cpu_cmd
    assert "--n-gpu-layers" in cpu_cmd and "0" in cpu_cmd

    rad_cfg = tmp_path / "radiance.yaml"
    rad_cfg.write_text("server: {host: 127.0.0.1, port: 8080}\nmodels: {}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        container.build_radiance_create_cmd(
            port=8080, hf_cache=tmp_path, radiance_config=rad_cfg, runtime="podman", gpu_index="cpu"
        )

    # --dry-run on create/use/restart/update executes zero container commands
    executed: list[list[str]] = []
    preset_file = tmp_path / "presets.ini"
    preset_file.write_text("[*]\n", encoding="utf-8")
    monkeypatch.setattr(containers, "get_runtime", lambda: "podman")
    monkeypatch.setattr(containers, "container_info", lambda name: None)
    monkeypatch.setattr(containers, "_prepare_target_config", lambda *a, **kw: (None, preset_file))
    monkeypatch.setattr(containers, "run_cmd", lambda cmd, **kw: executed.append(list(cmd)))

    parser = build_parser()
    cli.cmd_use(
        parser.parse_args(
            [
                "use",
                "llama-rocm",
                "qwen4-35b-a3b-gguf",
                "--gpu",
                "0",
                "--dry-run",
                "--hf-cache",
                str(tmp_path),
            ]
        )
    )
    out = capsys.readouterr().out
    assert executed == []
    assert "[dry-run]" in out
    assert "ROCR_VISIBLE_DEVICES=0" in out
    assert "would load 'qwen4-35b-a3b-gguf'" in out

    # --json on status, capabilities, and config show
    monkeypatch.setattr(hardware_cmd, "get_runtime", lambda: "podman")
    monkeypatch.setattr(hardware_cmd, "container_info", lambda name: None)
    monkeypatch.setattr(hardware_cmd, "preflight_port_and_engine", lambda h, p: (8080, None))
    cli.cmd_status(parser.parse_args(["status", "--json", "--hf-cache", str(tmp_path)]))
    stat_json = json.loads(capsys.readouterr().out)
    assert stat_json["runtime"] == "podman"
    assert len(stat_json["containers"]) == 3
    assert "version" in stat_json

    cli.cmd_capabilities(parser.parse_args(["capabilities", "--json"]))
    cap_json = json.loads(capsys.readouterr().out)
    assert "commands" in cap_json and "env_vars" in cap_json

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
                "paths": {"hf_cache": str(tmp_path)},
                "models": {},
            }
        ),
        encoding="utf-8",
    )
    cli.cmd_config(parser.parse_args(["config", "show", "--json", "--config", str(cfg_path)]))
    cfg_json = json.loads(capsys.readouterr().out)
    assert cfg_json["hardware"]["profile"] == "r9700"
    assert cfg_json["parallel"] == 4


def test_style_honors_no_color_and_force_color(monkeypatch):
    buf = io.StringIO()
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert style.green("ok", stream=buf) == "ok"

    monkeypatch.setenv("FORCE_COLOR", "1")
    assert "\033[32m" in style.green("ok", stream=buf)

    monkeypatch.setenv("NO_COLOR", "1")
    assert style.green("ok", stream=buf) == "ok"
    assert style.status_badge("running", stream=buf) == "running"

    # Also verify hardware.probe_local_devices always includes cpu
    devs = hardware.probe_local_devices(kfd_root=Path("/nonexistent"), drm_root=Path("/nonexistent"))
    assert [d.selector for d in devs] == ["cpu"]
