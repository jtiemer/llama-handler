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
    # Exact release (clean) -> Variant A bare `<version>`
    v_rel = version.VersionInfo(
        version="0.2.1",
        commit="964d15d",
        commits_since_tag=0,
        dirty=False,
        date="2026-12-14T12:00:00Z",
        base_tag="v0.2.1",
        base_tag_commit="964d15d",
    )
    assert v_rel.is_release is True
    assert v_rel.display_version == "0.2.1"
    assert version.format_version(v_rel) == "llama-handler 0.2.1 (964d15d, 2026-12-14T12:00:00Z)"

    # Exact release (dirty) -> Variant A `<version>-<sha>-dirty`
    v_rel_dirty = version.VersionInfo(
        version="0.2.1",
        commit="964d15d",
        commits_since_tag=0,
        dirty=True,
        date="2026-12-14T12:00:00Z",
        base_tag="v0.2.1",
        base_tag_commit="964d15d",
    )
    assert v_rel_dirty.is_release is False
    assert v_rel_dirty.display_version == "0.2.1-964d15d-dirty"
    assert (
        version.format_version(v_rel_dirty)
        == "llama-handler 0.2.1-964d15d-dirty (at v0.2.1 (964d15d), dirty, 2026-12-14T12:00:00Z)"
    )

    # 1 commit past release (singular)
    v_one = version.VersionInfo(
        version="0.2.1",
        commit="347fdd9",
        commits_since_tag=1,
        dirty=False,
        date="2026-12-21T03:33:00+01:00",
        base_tag="v0.2.1",
        base_tag_commit="964d15d",
    )
    assert v_one.display_version == "0.2.1-347fdd9"
    assert (
        version.format_version(v_one)
        == "llama-handler 0.2.1-347fdd9 (1 commit ahead of v0.2.1 (964d15d), 2026-12-21T03:33:00+01:00)"
    )

    # 3 commits past release (plural, clean & dirty)
    v_three = version.VersionInfo(
        version="0.2.1",
        commit="347fdd9",
        commits_since_tag=3,
        dirty=False,
        date="2026-12-21T03:33:00+01:00",
        base_tag="v0.2.1",
        base_tag_commit="964d15d",
    )
    assert (
        version.format_version(v_three)
        == "llama-handler 0.2.1-347fdd9 (3 commits ahead of v0.2.1 (964d15d), 2026-12-21T03:33:00+01:00)"
    )

    v_three_dirty = version.VersionInfo(
        version="0.2.1",
        commit="347fdd9",
        commits_since_tag=3,
        dirty=True,
        date="2026-12-21T03:33:00+01:00",
        base_tag="v0.2.1",
        base_tag_commit="964d15d",
    )
    assert (
        version.format_version(v_three_dirty) == "llama-handler 0.2.1-347fdd9-dirty "
        "(3 commits ahead of v0.2.1 (964d15d), dirty, 2026-12-21T03:33:00+01:00)"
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
    assert vi0.is_release is True
    assert vi0.display_version == "0.2.1"
    assert vi0.commits_since_tag == 0
    assert vi0.dirty is False
    assert vi0.date is not None and vi0.date.startswith("2026-12-14T12:00:00")
    assert vi0.commit is not None and len(vi0.commit) >= 7
    assert vi0.base_tag_commit == vi0.commit
    assert "ahead of" not in version.format_version(vi0)

    # 2 commits ahead + dirty working tree
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-qam", "c2"], cwd=repo, env=git_env, check=True)
    (repo / "a.txt").write_text("v3\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-qam", "c3"], cwd=repo, env=git_env, check=True)
    (repo / "a.txt").write_text("dirty\n", encoding="utf-8")

    vi2 = version.get_version_info(repo_root=repo)
    assert vi2.commits_since_tag == 2
    assert vi2.dirty is True
    assert vi2.display_version == f"0.2.1-{vi2.commit}-dirty"
    formatted = version.format_version(vi2)
    assert f"0.2.1-{vi2.commit}-dirty" in formatted
    assert f"2 commits ahead of v0.2.1 ({vi0.commit}), dirty, 2026-12-14T12:00:00" in formatted

    # Fallback to baked _build_info when no git repo is present
    no_git = tmp_path / "no-git"
    no_git.mkdir()
    fake_mod = SimpleNamespace(
        VERSION="0.2.1",
        COMMIT="abc1234",
        COMMITS_SINCE_TAG=4,
        DIRTY=False,
        DATE="2026-12-20T09:15:00Z",
        BASE_TAG="v0.2.1",
        BASE_TAG_COMMIT="964d15d",
    )
    monkeypatch.setattr(version.importlib, "import_module", lambda name: fake_mod)
    vi_baked = version.get_version_info(repo_root=no_git)
    assert (
        version.format_version(vi_baked)
        == "llama-handler 0.2.1-abc1234 (4 commits ahead of v0.2.1 (964d15d), 2026-12-20T09:15:00Z)"
    )


def test_grouped_help_grammar_and_typo_suggestions(capsys):
    help_text = build_parser().format_help()
    assert "llama-handler <action> [engine] [model] [options]" in help_text
    assert "lha           <action> [engine] [model] [options]" in help_text
    assert "Engine lifecycle:" in help_text
    assert "Model control:" in help_text
    assert "Inspection & telemetry:" in help_text
    assert "Config & shell:" in help_text

    # Subcommand typo suggestion: clean human-readable message (no raw `(choose from ...)` wall)
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["statu"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "error: unknown command 'statu'" in err
    assert "Did you mean: status" in err
    assert "llama-handler help" in err
    assert "choose from" not in err

    # Invalid engine choice formats cleanly with valid values & suggestion
    with pytest.raises(SystemExit) as exc_eng:
        build_parser().parse_args(["use", "radianc"])
    assert exc_eng.value.code == 2
    err_eng = capsys.readouterr().err
    assert "error: invalid value 'radianc' for engine" in err_eng
    assert "Did you mean: radiance?" in err_eng
    assert "Valid values:" in err_eng
    assert "choose from" not in err_eng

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
    # Fish installs both lazy completions and startup conf.d alias
    sh, dest, _ = completion.install_completion("fish", home=tmp_path)
    assert sh == "fish"
    assert dest == tmp_path / ".config" / "fish" / "completions" / "llama-handler.fish"
    assert dest.is_file()
    conf_dest = tmp_path / ".config" / "fish" / "conf.d" / "llama-handler.fish"
    assert conf_dest.is_file()
    assert "alias lha llama-handler" in conf_dest.read_text(encoding="utf-8")

    # Bash without --rc leaves ~/.bashrc untouched and tells user how to persist `lha`
    _, bash_dest, bash_hint = completion.install_completion("bash", home=tmp_path, update_rc=False)
    assert bash_dest.is_file()
    assert not (tmp_path / ".bashrc").exists()
    assert "--rc" in bash_hint

    # Bash with --rc idempotently appends the guarded source block to ~/.bashrc
    completion.install_completion("bash", home=tmp_path, update_rc=True)
    bashrc = tmp_path / ".bashrc"
    first_text = bashrc.read_text(encoding="utf-8")
    assert "# >>> llama-handler completion >>>" in first_text
    assert str(bash_dest) in first_text
    completion.install_completion("bash", home=tmp_path, update_rc=True)
    assert bashrc.read_text(encoding="utf-8") == first_text

    # Zsh with --rc idempotently appends fpath + guarded `lha` alias to ~/.zshrc
    completion.install_completion("zsh", home=tmp_path, update_rc=True)
    zshrc = tmp_path / ".zshrc"
    ztext = zshrc.read_text(encoding="utf-8")
    assert "alias lha='llama-handler'" in ztext
    assert "site-functions" in ztext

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


def test_help_and_version_subcommands_and_bare_invocation(capsys):
    # `llama-handler help` prints top-level grouped help (never rejects with "maybe you meant help-all")
    cli.main(["help"])
    out_help = capsys.readouterr().out
    assert "Commands by role:" in out_help
    assert "Engine lifecycle:" in out_help

    # Bare `llama-handler` with no arguments prints top-level help cleanly
    cli.main([])
    assert "Commands by role:" in capsys.readouterr().out

    # Bare command-group invocations (`config`, `completion`) print group help and exit 0
    cli.main(["config"])
    cfg_help = capsys.readouterr().out
    assert "init" in cfg_help and "render" in cfg_help

    cli.main(["completion"])
    comp_help = capsys.readouterr().out
    assert "install" in comp_help and "bash" in comp_help

    cli.main(["reverse-proxy"])
    rp_help = capsys.readouterr().out
    assert "init" in rp_help and "export-ca" in rp_help and "verify" in rp_help

    # `llama-handler help use` and nested `llama-handler help config render`
    cli.main(["help", "use"])
    out_use = capsys.readouterr().out
    assert "--replace" in out_use and "--dry-run" in out_use

    cli.main(["help", "config", "render"])
    assert "--download-missing" in capsys.readouterr().out

    # Unknown command in `help` suggests closest match
    with pytest.raises(SystemExit) as exc:
        cli.main(["help", "statu"])
    assert exc.value.code == 1
    assert "Did you mean: status" in capsys.readouterr().err

    # `llama-handler version` and `llama-handler version --json`
    cli.main(["version"])
    ver_out = capsys.readouterr().out.strip()
    assert ver_out.startswith("llama-handler ")

    cli.main(["version", "--json"])
    ver_json = json.loads(capsys.readouterr().out)
    assert "version" in ver_json and "display_version" in ver_json and "formatted" in ver_json


def test_path_alias_collision_skips_own_venv_and_detects_external(tmp_path: Path):
    """`$PATH` collision check uses `Path(executable).parent.resolve()` without symlink false positives."""
    sys_bin = tmp_path / "usr_bin"
    venv_bin = tmp_path / "venv" / "bin"
    sys_bin.mkdir(parents=True)
    venv_bin.mkdir(parents=True)

    # Simulate `.venv/bin/python -> /usr/bin/python3`
    real_py = sys_bin / "python3"
    real_py.write_text("#!/bin/sh\n", encoding="utf-8")
    real_py.chmod(0o755)
    venv_py = venv_bin / "python"
    venv_py.symlink_to(real_py)

    # Own `lha` inside venv_bin must NOT trigger a collision
    own_lha = venv_bin / "lha"
    own_lha.write_text("#!/bin/sh\n", encoding="utf-8")
    own_lha.chmod(0o755)
    path_env = f"{venv_bin}:{sys_bin}"
    assert (
        completion.find_path_alias_collision(
            "lha", path_env=path_env, executable=str(venv_py), argv0=str(venv_bin / "llama-handler")
        )
        is None
    )

    # An external `lha` in sys_bin MUST be detected (not skipped even though venv_py points into sys_bin)
    ext_lha = sys_bin / "lha"
    ext_lha.write_text("#!/bin/sh\n", encoding="utf-8")
    ext_lha.chmod(0o755)
    found = completion.find_path_alias_collision(
        "lha", path_env=path_env, executable=str(venv_py), argv0=str(venv_bin / "llama-handler")
    )
    assert found == ext_lha.resolve()

    # Invoked directly via ext_lha as argv0 skips self
    assert (
        completion.find_path_alias_collision(
            "lha", path_env=path_env, executable=str(venv_py), argv0=str(ext_lha)
        )
        is None
    )


def test_completion_stays_in_sync_with_parser_commands_and_flags():
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    global_set = set(completion.GLOBAL_FLAGS)

    # Every parser command or alias is either in TOP_LEVEL_COMMANDS or COMMAND_ALIASES
    known = set(completion.TOP_LEVEL_COMMANDS) | set(completion.COMMAND_ALIASES.keys())
    for name, sp in sub._name_parser_map.items():
        if name.startswith("_"):
            continue
        assert name in known, f"command/alias '{name}' missing from completion"
        canonical = completion.COMMAND_ALIASES.get(name, name)
        assert canonical in completion.SUBCOMMAND_FLAGS, f"'{canonical}' missing from SUBCOMMAND_FLAGS"
        parser_flags = {s for a in sp._actions for s in a.option_strings if s not in {"-h", "--help"}}
        sub_only = parser_flags - global_set
        comp_flags = set(completion.SUBCOMMAND_FLAGS[canonical])
        assert sub_only == comp_flags, (
            f"completion flag drift for '{name}' (canonical '{canonical}'): "
            f"parser={sorted(sub_only)} vs completion={sorted(comp_flags)}"
        )

    # Nested `config <action>` flags stay in sync too
    cfg_parser = sub._name_parser_map["config"]
    cfg_sub = next(a for a in cfg_parser._actions if isinstance(a, argparse._SubParsersAction))
    for action_name, sp in cfg_sub._name_parser_map.items():
        assert action_name in completion.CONFIG_ACTION_FLAGS
        parser_flags = {s for a in sp._actions for s in a.option_strings if s not in {"-h", "--help"}}
        sub_only = parser_flags - global_set
        assert sub_only == set(completion.CONFIG_ACTION_FLAGS[action_name]), (
            f"completion flag drift for 'config {action_name}'"
        )

    # Nested `reverse-proxy <action>` flags stay in sync too
    rp_parser = sub._name_parser_map["reverse-proxy"]
    rp_sub = next(a for a in rp_parser._actions if isinstance(a, argparse._SubParsersAction))
    for action_name, sp in rp_sub._name_parser_map.items():
        assert action_name in completion.REVERSE_PROXY_ACTION_FLAGS
        parser_flags = {s for a in sp._actions for s in a.option_strings if s not in {"-h", "--help"}}
        sub_only = parser_flags - global_set
        assert sub_only == set(completion.REVERSE_PROXY_ACTION_FLAGS[action_name]), (
            f"completion flag drift for 'reverse-proxy {action_name}'"
        )
