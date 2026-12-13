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
