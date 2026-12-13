"""Shared CLI helpers for config loading, rendering, memory limits, and health timeouts."""

from __future__ import annotations

import argparse
import importlib.resources
import os
import sys
from pathlib import Path
from typing import Any

from llama_handler.common import (
    DEFAULT_HEALTH_TIMEOUT,
    DEFAULT_RADIANCE_API_KEY_ENV,
    TARGETS,
    die,
)
from llama_handler.config import (
    MasterConfig,
    has_memory_reserves_configured,
    load_master_config,
    prompt_memory_reserves,
    render_llama_webui_json,
    render_presets_ini,
    render_radiance_yaml,
    save_memory_reserves_to_yaml,
)
from llama_handler.engines import get_radiance_api_key
from llama_handler.hardware import MemoryReserves, detect_hardware


def _is_interactive_tty() -> bool:
    if os.environ.get("LLAMA_HANDLER_NON_INTERACTIVE", "").strip() in {"1", "true", "yes"}:
        return False
    try:
        return bool(sys.stdin.isatty() and sys.stderr.isatty())
    except OSError:
        return False


def _ensure_first_run_memory_setup(args: argparse.Namespace) -> None:
    """On first interactive invocation, initialize config or prompt for VRAM/RAM reserves once."""
    if not _is_interactive_tty():
        return
    cfg_path = Path(args.config).expanduser().resolve()
    hw = detect_hardware(getattr(args, "hardware_profile", None))

    if not cfg_path.is_file():
        print(
            f"First-time setup: initializing {cfg_path} from skeleton...",
            file=sys.stderr,
        )
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        skeleton = (
            importlib.resources.files("llama_handler.data")
            .joinpath("models-config.example.yaml")
            .read_text(encoding="utf-8")
        )
        cfg_path.write_text(skeleton, encoding="utf-8")
        reserves = prompt_memory_reserves(hw)
        save_memory_reserves_to_yaml(cfg_path, reserves)
        print(f"Saved memory reserves to {cfg_path}.", file=sys.stderr)
        return

    import yaml

    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return
    if not isinstance(raw, dict) or has_memory_reserves_configured(raw):
        return

    print(
        f"First-time memory reserve setup for {cfg_path}:",
        file=sys.stderr,
    )
    reserves = prompt_memory_reserves(hw)
    save_memory_reserves_to_yaml(cfg_path, reserves)
    print(f"Saved memory reserves to {cfg_path}.", file=sys.stderr)


def _maybe_load_config(args: argparse.Namespace, *, required: bool = False) -> MasterConfig | None:
    cfg_path = Path(args.config).expanduser().resolve()
    if not cfg_path.is_file():
        if required:
            return load_master_config(
                cfg_path,
                hf_cache_override=args.hf_cache,
                preset_file_override=args.preset_file,
                parallel_override=getattr(args, "parallel", None),
                hardware_override=getattr(args, "hardware_profile", None),
            )
        return None
    return load_master_config(
        cfg_path,
        hf_cache_override=args.hf_cache,
        preset_file_override=args.preset_file,
        parallel_override=getattr(args, "parallel", None),
        hardware_override=getattr(args, "hardware_profile", None),
    )


def _prepare_target_config(
    target: str,
    args: argparse.Namespace,
    *,
    force_render: bool = False,
) -> tuple[MasterConfig | None, Path]:
    """Ensure the config file mounted into `target` exists and is up to date.

    Returns `(master_config_or_none, generated_file_path)`.
    """
    tcfg = TARGETS[target]
    parallel_arg = getattr(args, "parallel", None)
    parallel_forced = parallel_arg is not None

    if tcfg["engine"] == "radiance":
        cfg = _maybe_load_config(args, required=True)
        if cfg is None:
            die("failed to load master config")
        api_key_env = DEFAULT_RADIANCE_API_KEY_ENV if get_radiance_api_key() else None
        rad_path, wrote = render_radiance_yaml(
            cfg,
            port=args.port,
            lan=getattr(args, "lan", False),
            api_key_env=api_key_env,
            force=force_render,
            parallel_forced=parallel_forced,
        )
        if wrote:
            print(f"Rendered Radiance config: {rad_path}")
        return cfg, rad_path

    # llama.cpp engine: render presets.ini from master YAML if present (honoring mtime guard).
    cfg = _maybe_load_config(args, required=False)
    if cfg is not None:
        preset_path, wrote = render_presets_ini(
            cfg,
            force=force_render,
            parallel_forced=parallel_forced,
        )
        if wrote:
            print(
                f"Rendered llama.cpp presets: {preset_path} "
                f"(profile={cfg.hardware.name}, parallel={cfg.parallel})"
            )
        webui_path, webui_wrote = render_llama_webui_json(cfg, force=force_render)
        if webui_wrote and webui_path is not None:
            print(f"Rendered llama.cpp Web UI config: {webui_path}")
        return cfg, preset_path

    # Legacy fallback when no master YAML exists yet: require presets.ini on disk.
    preset_path = Path(args.hf_cache).expanduser().resolve() / args.preset_file
    if not preset_path.is_file():
        die(
            f"preset file not found: {preset_path} (and no master config at {args.config}; "
            "run `llama-handler config init`)"
        )
    return None, preset_path


def _effective_mem_limit_mib(
    args: argparse.Namespace,
    cfg: MasterConfig | None,
    hw: Any,
) -> int | None:
    max_ram_gb = getattr(args, "max_ram_gb", None)
    if max_ram_gb is not None:
        return None if max_ram_gb <= 0 else round(max_ram_gb * 1024)
    if cfg is not None:
        return cfg.memory_reserves.effective_container_ram_mib(hw.ram_mib)
    return MemoryReserves().effective_container_ram_mib(hw.ram_mib)


def _health_timeout_for(target: str, args: argparse.Namespace) -> float:
    """Resolve health-gate timeout: CLI --health-timeout > env > engine default (30s llama / 45s radiance)."""
    cli_val = getattr(args, "health_timeout", None)
    if cli_val is not None:
        if cli_val <= 0:
            die(f"invalid --health-timeout: {cli_val} (must be > 0)")
        return float(cli_val)
    if DEFAULT_HEALTH_TIMEOUT is not None:
        return DEFAULT_HEALTH_TIMEOUT
    return 45.0 if TARGETS[target]["engine"] == "radiance" else 30.0
