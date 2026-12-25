"""CLI handler for `config` subcommands (`init`, `memory`, `render`, `scan`, `show`)."""

from __future__ import annotations

import argparse
import importlib.resources
import json
from pathlib import Path

from llama_handler.cli.helpers import (
    _ensure_first_run_memory_setup,
    _is_interactive_tty,
    start_downloads_for_missing,
)
from llama_handler.cli.models import _cmd_models_scan
from llama_handler.common import DEFAULT_RADIANCE_API_KEY_ENV, die
from llama_handler.config import (
    MissingModel,
    get_container_network,
    get_llama_webui_settings,
    import_llama_webui_json,
    load_master_config,
    prompt_memory_reserves,
    render_llama_webui_json,
    render_presets_ini,
    render_radiance_yaml,
    save_llama_webui_to_yaml,
    save_memory_reserves_to_yaml,
)
from llama_handler.engines import get_radiance_api_key
from llama_handler.hardware import MemoryReserves, detect_hardware


def _resolve_reserves_from_cli_or_prompt(
    args: argparse.Namespace,
    *,
    existing: MemoryReserves | None,
    force_prompt: bool = False,
) -> MemoryReserves | None:
    """Resolve memory reserves from explicit CLI flags, or prompt interactively when appropriate."""
    base = existing or MemoryReserves()
    min_vram_gb = getattr(args, "min_vram_gb", None)
    min_ram_gb = getattr(args, "min_ram_free_gb", None)
    max_ram_gb = getattr(args, "max_llm_ram_gb", None)
    any_flag = any(v is not None for v in (min_vram_gb, min_ram_gb, max_ram_gb))

    if any_flag:
        for label, val in (
            ("--min-vram-gb", min_vram_gb),
            ("--min-ram-free-gb", min_ram_gb),
            ("--max-llm-ram-gb", max_ram_gb),
        ):
            if val is not None and val < 0:
                die(f"invalid {label}: {val} (must be >= 0)")
        return MemoryReserves(
            min_vram_free_mib=base.min_vram_free_mib if min_vram_gb is None else round(min_vram_gb * 1024),
            min_ram_free_mib=base.min_ram_free_mib if min_ram_gb is None else round(min_ram_gb * 1024),
            max_llm_ram_mib=(
                base.max_llm_ram_mib
                if max_ram_gb is None
                else (None if max_ram_gb == 0 else round(max_ram_gb * 1024))
            ),
        )

    if getattr(args, "non_interactive", False):
        return base if force_prompt else None

    if _is_interactive_tty():
        hw = detect_hardware(getattr(args, "hardware_profile", None))
        return prompt_memory_reserves(hw, existing=base)

    return base if force_prompt else None


def cmd_config(args: argparse.Namespace) -> None:
    action = getattr(args, "config_action", None)
    if not action:
        from llama_handler.cli.main import build_parser

        sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
        print(sub._name_parser_map["config"].format_help(), end="")
        return
    if action == "scan":
        _cmd_models_scan(args)
        return

    if action == "init":
        dest = Path(args.config).expanduser().resolve()
        if dest.exists() and not args.force:
            die(f"config already exists: {dest} (pass --force to overwrite)")
        dest.parent.mkdir(parents=True, exist_ok=True)
        skeleton = (
            importlib.resources.files("llama_handler.data")
            .joinpath("models-config.example.yaml")
            .read_text(encoding="utf-8")
        )
        dest.write_text(skeleton, encoding="utf-8")
        reserves = _resolve_reserves_from_cli_or_prompt(args, existing=None)
        if reserves is not None:
            save_memory_reserves_to_yaml(dest, reserves)
        print(f"Wrote master config to {dest}")
        return

    if action == "memory":
        dest = Path(args.config).expanduser().resolve()
        if not dest.is_file():
            die(f"master config not found: {dest} (run `llama-handler config init` first)")
        cfg = load_master_config(
            args.config,
            hf_cache_override=args.hf_cache,
            preset_file_override=args.preset_file,
            hardware_override=getattr(args, "hardware_profile", None),
        )
        reserves = _resolve_reserves_from_cli_or_prompt(args, existing=cfg.memory_reserves, force_prompt=True)
        if reserves is not None:
            save_memory_reserves_to_yaml(dest, reserves)
            eff = reserves.effective_container_ram_mib(cfg.hardware.ram_mib)
            eff_s = f"{eff / 1024:.1f} GiB" if eff is not None else "unlimited"
            print(
                f"Updated memory reserves in {dest} "
                f"(min VRAM free: {reserves.min_vram_free_mib} MiB, "
                f"min RAM free: {reserves.min_ram_free_mib} MiB, "
                f"effective container RAM cap: {eff_s})."
            )
        return

    if action == "import-webui":
        dest = Path(args.config).expanduser().resolve()
        if not dest.is_file():
            die(f"master config not found: {dest} (run `llama-handler config init` first)")
        webui_data = import_llama_webui_json(Path(args.json_file))
        save_llama_webui_to_yaml(dest, webui_data)
        cfg = load_master_config(
            dest,
            hf_cache_override=args.hf_cache,
            preset_file_override=args.preset_file,
            hardware_override=getattr(args, "hardware_profile", None),
        )
        webui_path, _ = render_llama_webui_json(cfg, force=True)
        print(f"Imported {len(webui_data)} Web UI setting(s) into {dest}")
        if webui_path is not None:
            print(f"Rendered llama.cpp Web UI config: {webui_path}")
        return

    _ensure_first_run_memory_setup(args)
    cfg = load_master_config(
        args.config,
        hf_cache_override=args.hf_cache,
        preset_file_override=args.preset_file,
        parallel_override=getattr(args, "parallel", None),
        hardware_override=getattr(args, "hardware_profile", None),
    )

    if action == "show":
        res = cfg.memory_reserves
        eff_cap = res.effective_container_ram_mib(cfg.hardware.ram_mib)
        models = cfg.raw.get("models") or {}
        if getattr(args, "json", False):
            print(
                json.dumps(
                    {
                        "config_path": str(cfg.path),
                        "hardware": {
                            "profile": cfg.hardware.name,
                            "label": cfg.hardware.label,
                            "unified_memory": cfg.hardware.unified_memory,
                        },
                        "parallel": cfg.parallel,
                        "memory_reserves": {
                            "min_vram_free_mib": res.min_vram_free_mib,
                            "min_ram_free_mib": res.min_ram_free_mib,
                            "max_llm_ram_mib": res.max_llm_ram_mib,
                            "effective_container_ram_mib": eff_cap,
                        },
                        "paths": {
                            "hf_cache": str(cfg.hf_cache),
                            "presets_path": str(cfg.presets_path),
                            "radiance_config_path": str(cfg.radiance_config_path),
                            "llama_webui_config_path": (
                                str(cfg.llama_webui_config_path)
                                if get_llama_webui_settings(cfg) is not None
                                else None
                            ),
                        },
                        "models": [
                            {
                                "key": k,
                                "engines": list(entry.get("engines") or []),
                                "enabled": entry.get("enabled", True) is not False,
                            }
                            for k, entry in models.items()
                            if isinstance(entry, dict)
                        ],
                    },
                    indent=2,
                )
            )
            return
        cap_s = f"{eff_cap} MiB ({eff_cap / 1024:.1f} GiB)" if eff_cap is not None else "unlimited"
        max_cfg_s = (
            f"{res.max_llm_ram_mib} MiB ({res.max_llm_ram_mib / 1024:.1f} GiB)"
            if res.max_llm_ram_mib is not None
            else "unlimited"
        )
        print(f"Master config:    {cfg.path}")
        print(f"Hardware profile: {cfg.hardware.name} ({cfg.hardware.label})")
        print(f"Parallelism:      {cfg.parallel}")
        print(f"Min VRAM free:    {res.min_vram_free_mib} MiB ({res.min_vram_free_mib / 1024:.1f} GiB)")
        print(f"Min RAM free:     {res.min_ram_free_mib} MiB ({res.min_ram_free_mib / 1024:.1f} GiB)")
        print(f"Max LLM RAM:      {max_cfg_s}  (effective container cap: {cap_s})")
        print(f"HF cache:         {cfg.hf_cache}")
        print(f"presets.ini path: {cfg.presets_path}")
        if get_llama_webui_settings(cfg) is not None:
            print(f"llama-webui.json: {cfg.llama_webui_config_path}")
        print(f"radiance.yaml:    {cfg.radiance_config_path}")
        print(f"Configured models ({len(models)}):")
        for k, entry in models.items():
            if not isinstance(entry, dict):
                continue
            engs = ",".join(entry.get("engines") or [])
            enabled = "" if entry.get("enabled", True) else " [disabled]"
            print(f"  - {k:<28} engines: {engs}{enabled}")
        return

    if action == "render":
        which = args.engine
        parallel_forced = getattr(args, "parallel", None) is not None
        missing: list[MissingModel] = []
        if which in {"all", "llama"}:
            p, wrote = render_presets_ini(
                cfg,
                force=args.force,
                parallel_forced=parallel_forced,
                missing_out=missing,
                warn_missing=True,
            )
            note = (
                "written"
                if wrote
                else "up-to-date (presets.ini newer than master YAML; use --force to overwrite)"
            )
            print(f"presets.ini:   {p} ({note})")
            wp, w_wrote = render_llama_webui_json(cfg, force=args.force)
            if wp is not None:
                w_note = "written" if w_wrote else "up-to-date"
                print(f"llama-webui:   {wp} ({w_note})")
        if which in {"all", "radiance"}:
            api_key_env = DEFAULT_RADIANCE_API_KEY_ENV if get_radiance_api_key() else None
            container_network = get_container_network(cfg, getattr(args, "network", None))
            p, wrote = render_radiance_yaml(
                cfg,
                port=args.port,
                lan=getattr(args, "lan", False),
                api_key_env=api_key_env,
                container_network=container_network,
                force=args.force,
                parallel_forced=parallel_forced,
                missing_out=missing,
                warn_missing=True,
            )
            note = "written" if wrote else "up-to-date"
            print(f"radiance.yaml: {p} ({note})")
        if missing and getattr(args, "download_missing", False):
            jobs = start_downloads_for_missing(missing, cfg, args)
            if jobs:
                print(
                    "Note: omitted models will be added to presets.ini / radiance.yaml "
                    "automatically once their background downloads succeed."
                )
        return
