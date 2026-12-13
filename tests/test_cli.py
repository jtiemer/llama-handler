"""Tests for CLI argparse tree, target aliases, global flag placement, and capabilities."""

from __future__ import annotations

from llama_handler.cli import build_parser, cmd_capabilities
from llama_handler.common import resolve_target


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
