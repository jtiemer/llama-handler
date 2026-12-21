"""Tests for Hugging Face `models add <owner/repo>` background download helper."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_handler import cli, hf
from llama_handler.cli import build_parser


def test_find_hf_cli_prefers_hf_then_legacy_then_dies(monkeypatch, capsys):
    monkeypatch.setattr(
        hf.shutil, "which", lambda n: f"/usr/bin/{n}" if n in {"hf", "huggingface-cli"} else None
    )
    assert hf.find_hf_cli() == ("/usr/bin/hf", True)

    monkeypatch.setattr(
        hf.shutil, "which", lambda n: "/usr/bin/huggingface-cli" if n == "huggingface-cli" else None
    )
    assert hf.find_hf_cli() == ("/usr/bin/huggingface-cli", False)

    monkeypatch.setattr(hf.shutil, "which", lambda n: None)
    with pytest.raises(SystemExit) as exc:
        hf.find_hf_cli()
    assert exc.value.code == 1
    assert "uv tool install" in capsys.readouterr().err


def test_check_hf_login_handles_modern_legacy_and_unauthenticated(monkeypatch, capsys):
    seen: list[list[str]] = []

    def fake_ok(cmd, **kw):
        seen.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="alice\n", stderr="")

    monkeypatch.setattr(hf, "run_cmd", fake_ok)
    assert hf.check_hf_login("/usr/bin/hf", True) == "alice"
    assert seen[-1] == ["/usr/bin/hf", "auth", "whoami"]

    assert hf.check_hf_login("/usr/bin/huggingface-cli", False) == "alice"
    assert seen[-1] == ["/usr/bin/huggingface-cli", "whoami"]

    monkeypatch.setattr(
        hf,
        "run_cmd",
        lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="Not logged in"),
    )
    with pytest.raises(SystemExit) as exc:
        hf.check_hf_login("/usr/bin/hf", True)
    assert exc.value.code == 1
    assert "hf auth login" in capsys.readouterr().err


def test_start_hf_download_spawns_detached_process(tmp_path: Path, monkeypatch):
    popen_calls: list[tuple[list[str], dict]] = []

    monkeypatch.setattr(hf, "find_hf_cli", lambda: ("/usr/bin/hf", True))
    monkeypatch.setattr(hf, "check_hf_login", lambda cli_path, modern: "alice")

    def fake_popen(cmd, **kw):
        popen_calls.append((list(cmd), kw))
        return SimpleNamespace(pid=4242)

    monkeypatch.setattr(hf.subprocess, "Popen", fake_popen)

    pid, log_path = hf.start_hf_download(
        "unsloth/Qwen4-35B-A3B-GGUF",
        tmp_path,
        include=["*Q4_K_M*.gguf"],
        revision="main",
    )
    assert pid == 4242
    assert log_path == tmp_path / "unsloth--Qwen4-35B-A3B-GGUF.download.log"
    assert log_path.exists()
    assert len(popen_calls) == 1
    cmd, kw = popen_calls[0]
    assert cmd == [
        "/usr/bin/hf",
        "download",
        "unsloth/Qwen4-35B-A3B-GGUF",
        "--cache-dir",
        str(tmp_path / "hub"),
        "--revision",
        "main",
        "--include",
        "*Q4_K_M*.gguf",
    ]
    assert kw["start_new_session"] is True
    assert kw["stderr"] == hf.subprocess.STDOUT


def test_cli_models_add_parsing_and_missing_repo(tmp_path: Path, monkeypatch, capsys):
    parser = build_parser()

    # Bare `models` still parses cleanly with action=None
    bare = parser.parse_args(["models"])
    assert bare.action is None
    assert bare.repo is None

    # `models add` without repo exits cleanly with usage hint
    missing = parser.parse_args(["models", "add"])
    with pytest.raises(SystemExit) as exc:
        cli.cmd_models(missing)
    assert exc.value.code == 1
    assert "missing repository ID" in capsys.readouterr().err

    # `models add owner/repo --include '*.rad'` delegates to start_hf_download
    from llama_handler.cli import models as cli_models

    captured: list[tuple] = []
    monkeypatch.setattr(
        cli_models,
        "start_hf_download",
        lambda repo, cache, include, revision: (
            captured.append((repo, cache, include, revision)),
            (9999, cache / "org--repo.download.log"),
        )[1],
    )
    args = parser.parse_args(
        ["models", "add", "org/repo", "--hf-cache", str(tmp_path), "--include", "*.rad", "--revision", "v1"]
    )
    cli.cmd_models(args)
    out = capsys.readouterr().out
    assert "PID 9999" in out
    assert "tail -f" in out
    assert captured == [("org/repo", tmp_path.resolve(), ["*.rad"], "v1")]


def test_start_managed_hf_download_deduplicates_and_tracks_active(tmp_path: Path, monkeypatch):
    popen_calls: list[list[str]] = []

    monkeypatch.setattr(hf, "find_hf_cli", lambda: ("/usr/bin/hf", True))
    monkeypatch.setattr(hf, "check_hf_login", lambda cli_path, modern: "alice")
    monkeypatch.setattr(hf, "_pid_is_alive", lambda pid: pid == 5555)

    def fake_popen(cmd, **kw):
        popen_calls.append(list(cmd))
        return SimpleNamespace(pid=5555)

    monkeypatch.setattr(hf.subprocess, "Popen", fake_popen)

    cfg_path = tmp_path / "models-config.yaml"
    cfg_path.write_text("version: 1\n", encoding="utf-8")

    job1 = hf.start_managed_hf_download(
        "org/Test-Rad",
        tmp_path,
        include=["model.rad"],
        config_path=cfg_path,
        port=8080,
    )
    assert job1.pid == 5555
    assert job1.already_running is False
    assert job1.state_path.is_file()
    assert len(popen_calls) == 1
    assert "--worker" in popen_calls[0]

    # Active listing returns the live download
    active = hf.list_active_downloads(tmp_path)
    assert len(active) == 1
    assert active[0].pid == 5555
    assert active[0].repo == "org/Test-Rad"

    # Second call for same repo+include deduplicates instead of spawning a second process
    job2 = hf.start_managed_hf_download(
        "org/Test-Rad",
        tmp_path,
        include=["model.rad"],
        config_path=cfg_path,
        port=8080,
    )
    assert job2.already_running is True
    assert job2.pid == 5555
    assert len(popen_calls) == 1

    # Once PID dies, list_active_downloads marks it stale and returns empty
    monkeypatch.setattr(hf, "_pid_is_alive", lambda pid: False)
    assert hf.list_active_downloads(tmp_path) == []


def test_run_download_worker_updates_configs_only_on_success(tmp_path: Path, monkeypatch):
    import json

    import yaml

    hf_cache = tmp_path / "hf"
    rad_cfg = tmp_path / "generated" / "radiance.yaml"
    master = tmp_path / "models-config.yaml"
    master.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "hardware": {"profile": "r9700", "parallel": 4},
                "paths": {
                    "hf_cache": str(hf_cache),
                    "presets_file": "presets.ini",
                    "radiance_config": str(rad_cfg),
                },
                "models": {
                    "m-rad": {
                        "engines": ["radiance"],
                        "radiance": {"id": "test-rad", "model": "hf:org/Test-Rad:model.rad"},
                    }
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # Initial render on empty cache omits the missing model
    from llama_handler.config import load_master_config, render_radiance_yaml

    cfg = load_master_config(master)
    render_radiance_yaml(cfg, port=9090, lan=True, api_key_env="RADIANCE_API_KEY", force=True)
    initial_doc = yaml.safe_load(rad_cfg.read_text(encoding="utf-8"))
    assert initial_doc["models"] == {}
    assert initial_doc["server"] == {
        "host": "0.0.0.0",  # noqa: S104 - verifying --lan server host rendering
        "port": 9090,
        "api-key-env": "RADIANCE_API_KEY",
    }
    initial_text = rad_cfg.read_text(encoding="utf-8")

    # 1. Failed download MUST NOT modify radiance.yaml or presets.ini
    fail_state = tmp_path / "fail.json"
    fail_state.write_text(
        json.dumps(
            {
                "pid": 0,
                "status": "running",
                "repo": "org/Test-Rad",
                "include": ["model.rad"],
                "revision": None,
                "cli_path": "/usr/bin/hf",
                "hf_cache": str(hf_cache),
                "config_path": str(master),
                "port": None,
                "lan": None,
                "api_key_env": None,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(hf.subprocess, "run", lambda cmd, check=False: SimpleNamespace(returncode=1))
    assert hf.run_download_worker(fail_state) == 1
    assert json.loads(fail_state.read_text(encoding="utf-8"))["status"] == "failed"
    assert rad_cfg.read_text(encoding="utf-8") == initial_text

    # 2. Successful download populates cache and updates radiance.yaml preserving port/LAN/auth!
    ok_state = tmp_path / "ok.json"
    ok_state.write_text(fail_state.read_text(encoding="utf-8"), encoding="utf-8")

    def fake_hf_download_ok(cmd, check=False):
        snap = hf_cache / "hub" / "models--org--Test-Rad" / "snapshots" / "rev1"
        snap.mkdir(parents=True, exist_ok=True)
        (hf_cache / "hub" / "models--org--Test-Rad" / "refs").mkdir(parents=True, exist_ok=True)
        (hf_cache / "hub" / "models--org--Test-Rad" / "refs" / "main").write_text("rev1\n")
        (snap / "model.rad").write_bytes(b"RAD2")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(hf.subprocess, "run", fake_hf_download_ok)
    assert hf.run_download_worker(ok_state) == 0
    assert json.loads(ok_state.read_text(encoding="utf-8"))["status"] == "completed"

    updated_doc = yaml.safe_load(rad_cfg.read_text(encoding="utf-8"))
    assert updated_doc["server"] == {
        "host": "0.0.0.0",  # noqa: S104 - verifying --lan server host preservation
        "port": 9090,
        "api-key-env": "RADIANCE_API_KEY",
    }
    expected_rad = "/models/models--org--Test-Rad/snapshots/rev1/model.rad"
    assert updated_doc["models"]["test-rad"]["model"] == expected_rad
