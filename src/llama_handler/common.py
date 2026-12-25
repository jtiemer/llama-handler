"""Shared constants, backend definitions, and error/subprocess helpers."""

from __future__ import annotations

import difflib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, NoReturn


def die(msg: str, code: int = 1) -> NoReturn:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def parse_env_port(name: str, default: int) -> int:
    """Parse a TCP port from an environment variable, exiting cleanly on invalid input."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        port = int(raw.strip())
    except ValueError:
        die(f"invalid {name}: {raw!r} (must be an integer between 1 and 65535)")
    if not (1 <= port <= 65535):
        die(f"invalid {name}: {raw!r} (port out of range 1..65535)")
    return port


def parse_env_positive_float(name: str, default: float | None) -> float | None:
    """Parse a positive float from an environment variable, exiting cleanly on invalid input."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        die(f"invalid {name}: {raw!r} (must be a positive number)")
    if val <= 0:
        die(f"invalid {name}: {raw!r} (must be > 0)")
    return val


DEFAULT_HOST = os.environ.get("LLAMA_HANDLER_HOST", "127.0.0.1")
DEFAULT_PORT = parse_env_port("LLAMA_HANDLER_PORT", 8080)
DEFAULT_HEALTH_TIMEOUT = parse_env_positive_float("LLAMA_HANDLER_HEALTH_TIMEOUT", None)
DEFAULT_HF_CACHE = os.environ.get(
    "LLAMA_HANDLER_HF_CACHE",
    str(Path.home() / ".cache" / "huggingface"),
)
DEFAULT_PRESET_REL = "presets.ini"

_XDG_CONFIG_HOME = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
DEFAULT_CONFIG_PATH = os.environ.get(
    "LLAMA_HANDLER_CONFIG",
    str(_XDG_CONFIG_HOME / "llama-handler" / "models-config.yaml"),
)
DEFAULT_RADIANCE_CONFIG_PATH = str(_XDG_CONFIG_HOME / "llama-handler" / "generated" / "radiance.yaml")
DEFAULT_LLAMA_WEBUI_CONFIG_PATH = str(_XDG_CONFIG_HOME / "llama-handler" / "generated" / "llama-webui.json")
DEFAULT_CPU_POWER_STATE_PATH = str(_XDG_CONFIG_HOME / "llama-handler" / "cpu-power-state.json")
DEFAULT_RADIANCE_IMAGE = os.environ.get(
    "RADIANCE_IMAGE",
    "docker.io/stilldeadcode/radiance:latest",
)
DEFAULT_RADIANCE_API_KEY_ENV = "RADIANCE_API_KEY"
DEFAULT_LLAMA_ROCM_IMAGE = os.environ.get(
    "LLAMA_HANDLER_ROCM_IMAGE",
    "ghcr.io/ggml-org/llama.cpp:server-rocm",
)
DEFAULT_LLAMA_VULKAN_IMAGE = os.environ.get(
    "LLAMA_HANDLER_VULKAN_IMAGE",
    "ghcr.io/ggml-org/llama.cpp:server-vulkan",
)
DEFAULT_RUNTIME = os.environ.get("LLAMA_HANDLER_RUNTIME", "auto")
DEFAULT_NETWORK = os.environ.get("LLAMA_HANDLER_NETWORK", "").strip() or None
DEFAULT_METRICS_DIR = os.environ.get(
    "LLAMA_HANDLER_METRICS_DIR",
    str(_XDG_CONFIG_HOME / "llama-handler" / "metrics"),
)

ENV_VARS: list[tuple[str, str, str]] = [
    ("LLAMA_HANDLER_HOST", DEFAULT_HOST, "inference server API host"),
    ("LLAMA_HANDLER_PORT", str(DEFAULT_PORT), "inference server API / container port"),
    ("LLAMA_HANDLER_HF_CACHE", DEFAULT_HF_CACHE, "host Hugging Face cache directory"),
    ("LLAMA_HANDLER_CONFIG", DEFAULT_CONFIG_PATH, "master models-config.yaml path"),
    ("LLAMA_HANDLER_METRICS_DIR", DEFAULT_METRICS_DIR, "Parquet performance metrics directory"),
    (
        "LLAMA_HANDLER_HEALTH_TIMEOUT",
        str(DEFAULT_HEALTH_TIMEOUT)
        if DEFAULT_HEALTH_TIMEOUT is not None
        else "auto (30s llama / 45s radiance)",
        "health-gate timeout override in seconds",
    ),
    ("LLAMA_HANDLER_RUNTIME", DEFAULT_RUNTIME, "container runtime override (auto, podman, docker)"),
    (
        "LLAMA_HANDLER_NETWORK",
        DEFAULT_NETWORK or "<unset>",
        "optional shared container network (e.g. llama-paddock for Caddy proxy)",
    ),
    ("RADIANCE_IMAGE", DEFAULT_RADIANCE_IMAGE, "Radiance container image"),
    ("RADIANCE_API_KEY", "<unset>", "optional Radiance API key (required with --lan unless overridden)"),
]

# Canonical container targets. Every target corresponds to one container
# (managed by podman or docker) and one engine family ("llama" or "radiance").
TARGETS: dict[str, dict[str, Any]] = {
    "llama-rocm": {
        "engine": "llama",
        "backend": "rocm",
        "image": DEFAULT_LLAMA_ROCM_IMAGE,
        "container": "llama-rocm",
        "devices": ["/dev/kfd", "/dev/dri"],
        "needs_gpu_groups": True,
        # /dev/kfd access needs host group propagation and relaxed seccomp.
        "run_opts": [
            "--security-opt",
            "seccomp=unconfined",
            "--ipc=host",
        ],
    },
    "llama-vulkan": {
        "engine": "llama",
        "backend": "vulkan",
        "image": DEFAULT_LLAMA_VULKAN_IMAGE,
        "container": "llama-vulkan",
        "devices": ["/dev/dri"],
        "needs_gpu_groups": False,
        "run_opts": [],
    },
    "radiance": {
        "engine": "radiance",
        "backend": "rocm",
        "image": DEFAULT_RADIANCE_IMAGE,
        "container": "radiance",
        "devices": ["/dev/kfd", "/dev/dri"],
        "needs_gpu_groups": True,
        "run_opts": [
            "--init",
            "--ulimit",
            "memlock=-1",
        ],
    },
}

TARGET_ALIASES: dict[str, str] = {
    "rocm": "llama-rocm",
    "vulkan": "llama-vulkan",
    "llama-rocm": "llama-rocm",
    "llama-vulkan": "llama-vulkan",
    "radiance": "radiance",
}

ALL_TARGET_CHOICES: list[str] = ["llama-rocm", "llama-vulkan", "radiance", "rocm", "vulkan"]


def resolve_target(name: str) -> str:
    """Resolve a CLI target name or legacy alias to its canonical target key."""
    target = TARGET_ALIASES.get(name)
    if target is None:
        valid = ", ".join(sorted(TARGETS.keys()))
        matches = difflib.get_close_matches(name, ALL_TARGET_CHOICES, n=2, cutoff=0.5)
        hint = f" Did you mean: {', '.join(matches)}?" if matches else ""
        die(f"unknown target '{name}' (expected one of: {valid}; aliases: rocm, vulkan).{hint}")
    return target


def run_cmd(
    cmd: list[str],
    capture: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            text=True,
            capture_output=capture,
            check=check,
        )
    except FileNotFoundError:
        die(f"required command not found: {cmd[0]}")
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        detail = f": {stderr}" if stderr else f" (exit {exc.returncode})"
        die(f"command failed: {' '.join(cmd)}{detail}", code=exc.returncode)
