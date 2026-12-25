"""CLI handlers for model lifecycle & parallelism (`models`, `load`, `unload`, `reload`, `parallel`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llama_handler.cli.containers import _use_target
from llama_handler.cli.helpers import (
    _maybe_load_config,
    _prepare_target_config,
    handle_missing_model_for_load,
)
from llama_handler.common import die
from llama_handler.config import load_master_config, render_presets_ini, scan_hf_cache
from llama_handler.container import preflight_port_and_engine
from llama_handler.engines import (
    fetch_models_raw,
    load_model,
    normalize_models,
    resolve_model,
    set_radiance_parallel,
    unload_model,
)
from llama_handler.hf import start_hf_download


def _require_live_engine(args: argparse.Namespace) -> tuple[int, str]:
    eff_port, engine = preflight_port_and_engine(args.host, args.port)
    if engine is None:
        die(
            f"cannot reach any llama.cpp or Radiance server at http://{args.host}:{args.port}. "
            "Run `llama-handler status` or `llama-handler use <llama-rocm|llama-vulkan|radiance>`."
        )
    return eff_port, engine


def cmd_models(args: argparse.Namespace) -> None:
    if getattr(args, "action", None) == "add":
        if not getattr(args, "repo", None):
            die("missing repository ID; usage: `llama-handler models add <owner/repo> [--include PATTERN]`")
        hf_cache = Path(args.hf_cache).expanduser().resolve()
        pid, log_path = start_hf_download(
            args.repo,
            hf_cache,
            include=getattr(args, "include", []),
            revision=getattr(args, "revision", None),
        )
        print(f"Started background Hugging Face download for '{args.repo}' (PID {pid})")
        print(f"  Cache:   {hf_cache / 'hub'}")
        print(f"  Log:     {log_path}")
        print(f"  Follow:  tail -f {log_path}")
        print("  Next:    run `llama-handler config scan` once finished to register it in models-config.yaml")
        return

    if getattr(args, "scan", False):
        _cmd_models_scan(args)
        return

    eff_port, engine = _require_live_engine(args)
    if args.reload:
        # Refresh generated config before asking the live server to reload it.
        target_hint = "radiance" if engine == "radiance" else "llama-rocm"
        _prepare_target_config(target_hint, args, warn_missing=True)

    raw = fetch_models_raw(args.host, eff_port, engine, reload_config=args.reload)
    if args.json:
        print(json.dumps(raw, indent=2))
        return

    models = normalize_models(raw, engine)
    if not models:
        print(f"No models reported by {engine}.")
        return

    if engine == "radiance":
        print(f"{'#':>2}  {'STATE':<9}  {'IN-FLIGHT':<9}  {'MAX-SEQ':<7}  {'KIND':<7}  MODEL")
        print(f"{'--':>2}  {'-' * 9}  {'-' * 9}  {'-' * 7}  {'-' * 7}  {'-' * 36}")
        for i, m in enumerate(models, start=1):
            inf_s = f"{m.in_flight}" + (f"+{m.waiting}" if m.waiting else "")
            cap_s = str(m.max_in_flight or m.max_num_seqs or "-")
            print(f"{i:>2}  {m.status:<9}  {inf_s:<9}  {cap_s:<7}  {m.source:<7}  {m.id}")
    else:
        print(f"{'#':>2}  {'STATUS':<9}  {'SOURCE':<6}  {'SIDECARS':<10}  MODEL")
        print(f"{'--':>2}  {'-' * 9}  {'-' * 6}  {'-' * 10}  {'-' * 40}")
        for i, m in enumerate(models, start=1):
            sidecars = ",".join(m.sidecars) or "-"
            print(f"{i:>2}  {m.status:<9}  {m.source:<6}  {sidecars:<10}  {m.id}")


def _cmd_models_scan(args: argparse.Namespace) -> None:
    hf_cache = Path(args.hf_cache).expanduser().resolve()
    scanned = scan_hf_cache(hf_cache)
    if args.json:
        print(
            json.dumps(
                [
                    {
                        "repo_id": s.repo_id,
                        "kind": s.kind,
                        "engines": s.engines,
                        "quant_tags": s.quant_tags,
                        "files": s.files,
                        "architecture": s.architecture,
                    }
                    for s in scanned
                ],
                indent=2,
            )
        )
        return
    if not scanned:
        print(f"No GGUF, RAD, or HF checkpoint models found under {hf_cache / 'hub'}.")
        return
    print(f"Cached models in {hf_cache / 'hub'}:")
    print(f"{'KIND':<10}  {'ENGINES':<26}  REPO")
    print(f"{'-' * 10}  {'-' * 26}  {'-' * 44}")
    for s in scanned:
        eng = ",".join(s.engines) or "(unsupported)"
        qnote = f"  [{', '.join(s.quant_tags)}]" if s.quant_tags else ""
        anote = f"  (arch: {s.architecture})" if not s.engines and s.architecture else ""
        print(f"{s.kind:<10}  {eng:<26}  {s.repo_id}{qnote}{anote}")


def _find_live_model(models: list, selector: str):
    for m in models:
        if m.id == selector:
            return m
    if selector.isdigit():
        idx = int(selector)
        if 1 <= idx <= len(models):
            return models[idx - 1]
    return None


def cmd_load(args: argparse.Namespace) -> None:
    eff_port, engine = _require_live_engine(args)
    models = normalize_models(fetch_models_raw(args.host, eff_port, engine), engine)
    target = _find_live_model(models, args.target)
    if target is None:
        cfg = _maybe_load_config(args, required=False)
        if cfg is not None:
            res = handle_missing_model_for_load(args.target, engine, models, cfg, args)
            if res is not None:
                if res.action == "exit_clean":
                    return
                if res.action == "switch_target" and res.target:
                    _use_target(args, res.target, check_missing=False)
                    return
                if res.action == "load_model" and res.model_id:
                    target = resolve_model(models, res.model_id)
        if target is None:
            target = resolve_model(models, args.target)
    if target.status in {"loaded", "resident"}:
        print(f"Already {target.status}: {target.id}")
        return
    print(f"Loading {target.id} on {engine}...")
    final = load_model(
        args.host,
        eff_port,
        engine,
        target.id,
        no_wait=args.no_wait,
        timeout=args.timeout,
    )
    if final is not None:
        print(f"Model {target.id}: {final}")


def cmd_unload(args: argparse.Namespace) -> None:
    eff_port, engine = _require_live_engine(args)
    models = normalize_models(fetch_models_raw(args.host, eff_port, engine), engine)
    target = resolve_model(models, args.target)
    if target.status in {"unloaded", "cold"} and not getattr(args, "park", False):
        print(f"Already {target.status}: {target.id}")
        return
    action = "Parking" if getattr(args, "park", False) and engine == "radiance" else "Unloading"
    print(f"{action} {target.id} on {engine}...")
    final = unload_model(
        args.host,
        eff_port,
        engine,
        target.id,
        park=getattr(args, "park", False),
        no_wait=args.no_wait,
        timeout=args.timeout,
    )
    if final is not None:
        print(f"Model {target.id}: {final}")


def cmd_reload(args: argparse.Namespace) -> None:
    eff_port, engine = _require_live_engine(args)
    # Re-render config from master YAML before reloading server.
    target_hint = "radiance" if engine == "radiance" else "llama-rocm"
    _prepare_target_config(
        target_hint,
        args,
        force_render=getattr(args, "force_render", False),
        warn_missing=True,
    )

    if not args.target:
        raw = fetch_models_raw(args.host, eff_port, engine, reload_config=True)
        models = normalize_models(raw, engine)
        cfg_label = "radiance.yaml" if engine == "radiance" else "presets.ini"
        print(f"Reloaded {cfg_label} ({len(models)} models available on {engine}).")
        for i, m in enumerate(models, start=1):
            print(f"  {i:>2}. [{m.status}] {m.id}")
        return

    models = normalize_models(fetch_models_raw(args.host, eff_port, engine), engine)
    target = resolve_model(models, args.target)
    if target.status not in {"unloaded", "cold"}:
        print(f"Unloading {target.id}...")
        unload_model(args.host, eff_port, engine, target.id, timeout=args.timeout)

    print(f"Reloading {'radiance.yaml' if engine == 'radiance' else 'presets.ini'}...")
    models_after = normalize_models(
        fetch_models_raw(args.host, eff_port, engine, reload_config=True),
        engine,
    )
    if not any(m.id == target.id for m in models_after):
        die(f"model '{target.id}' is no longer listed after reload; check your config")

    print(f"Loading {target.id}...")
    final = load_model(
        args.host,
        eff_port,
        engine,
        target.id,
        no_wait=args.no_wait,
        timeout=args.timeout,
    )
    if final is not None:
        print(f"Model {target.id}: {final}")


def cmd_parallel(args: argparse.Namespace) -> None:
    """Adjust client parallelism live (Radiance) or re-render configs."""
    eff_port, engine = preflight_port_and_engine(args.host, args.port)
    if engine == "radiance":
        model_id: str | None = None
        if args.model:
            models = normalize_models(fetch_models_raw(args.host, eff_port, engine), engine)
            model_id = resolve_model(models, args.model).id
        res = set_radiance_parallel(args.host, eff_port, args.count, model_id=model_id)
        scope = f"model '{model_id}'" if model_id else "fleet"
        print(f"Updated Radiance live max-in-flight ({scope}): {res or args.count}")
        return

    # For llama.cpp (or when no server is running), re-render presets.ini & reload if reachable.
    cfg = load_master_config(
        args.config,
        hf_cache_override=args.hf_cache,
        preset_file_override=args.preset_file,
        parallel_override=args.count,
        hardware_override=getattr(args, "hardware_profile", None),
    )
    preset_path, _ = render_presets_ini(cfg, force=True, parallel_forced=True)
    print(f"Rendered {preset_path} with parallel = {args.count}.")
    if engine == "llama":
        fetch_models_raw(args.host, eff_port, "llama", reload_config=True)
        print(
            "Reloaded presets.ini on running llama-server "
            "(reload active model for new slot count to take effect)."
        )
