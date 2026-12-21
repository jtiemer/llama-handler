"""CLI handlers for container lifecycle commands."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from llama_handler.cli.helpers import (
    _effective_mem_limit_mib,
    _ensure_first_run_memory_setup,
    _health_timeout_for,
    _maybe_load_config,
    _prepare_target_config,
    handle_missing_models_for_target,
)
from llama_handler.common import DEFAULT_PORT, TARGETS, die, resolve_target, run_cmd
from llama_handler.config import get_llama_no_webui, get_llama_webui_settings, get_radiance_image
from llama_handler.container import (
    build_llama_create_cmd,
    build_radiance_create_cmd,
    container_exists,
    container_info,
    get_runtime,
    host_ports_from_info,
    print_container_logs,
    stop_other_running_targets,
    wait_for_port_free,
)
from llama_handler.engines import (
    check_engine_busy,
    engine_webui_url,
    set_radiance_parallel,
    wait_for_server,
)
from llama_handler.hardware import DEFAULT_MIN_VRAM_FREE_MIB, detect_hardware


def _do_create(args: argparse.Namespace, target: str, *, check_missing: bool = True) -> None:
    _ensure_first_run_memory_setup(args)
    tcfg = TARGETS[target]
    name = tcfg["container"]
    cfg, generated_path = _prepare_target_config(
        target, args, force_render=getattr(args, "force_render", False)
    )

    if check_missing and cfg is not None:
        res = handle_missing_models_for_target(target, cfg, args)
        if res.action == "exit_clean":
            return
        if res.action == "switch_target" and res.target:
            _use_target(args, res.target, check_missing=False)
            return

    if container_exists(name):
        if not args.replace:
            die(f"container '{name}' already exists (use --replace or `update {target}`)")
        print(f"Removing existing container '{name}'...")
        run_cmd([get_runtime(), "rm", "-f", name])

    # Stop any other running engine container if idle; refuse with warning if busy.
    stop_other_running_targets(target, args.host, args.port, force=getattr(args, "force", False))

    if tcfg["engine"] == "radiance":
        hw = cfg.hardware if cfg else detect_hardware(getattr(args, "hardware_profile", None))
        mem_limit_mib = _effective_mem_limit_mib(args, cfg, hw)
        cmd = build_radiance_create_cmd(
            port=args.port,
            hf_cache=cfg.hf_cache if cfg else Path(args.hf_cache),
            radiance_config=generated_path,
            cfg=cfg,
            lan=getattr(args, "lan", False),
            restart=getattr(args, "restart", None),
            gpu_index=getattr(args, "gpu", None),
            seccomp=getattr(args, "seccomp", None),
            extra_args=getattr(args, "extra", []),
            allow_keyless_lan=getattr(args, "allow_keyless_lan", False),
            memory_limit_mib=mem_limit_mib,
        )
        image_label = get_radiance_image(cfg)
    else:
        hw = cfg.hardware if cfg else detect_hardware(getattr(args, "hardware_profile", None))
        hf_cache = cfg.hf_cache if cfg else Path(args.hf_cache)
        try:
            preset_rel = str(generated_path.relative_to(hf_cache))
        except ValueError:
            preset_rel = args.preset_file
        cli_margin = getattr(args, "memory_margin", None)
        if cli_margin is not None:
            eff_margin: int | None = cli_margin
        elif not hw.unified_memory:
            eff_margin = cfg.memory_reserves.min_vram_free_mib if cfg else DEFAULT_MIN_VRAM_FREE_MIB
        else:
            eff_margin = None
        mem_limit_mib = _effective_mem_limit_mib(args, cfg, hw)
        no_webui = bool(getattr(args, "no_webui", False) or get_llama_no_webui(cfg))
        webui_cfg_path = (
            cfg.llama_webui_config_path
            if not no_webui and cfg is not None and get_llama_webui_settings(cfg) is not None
            else None
        )
        cmd = build_llama_create_cmd(
            target,
            port=args.port,
            hf_cache=hf_cache,
            preset_file=preset_rel,
            models_max=1 if getattr(args, "models_max", None) is None else args.models_max,
            memory_margin=eff_margin,
            extra_args=getattr(args, "extra", []),
            lan=getattr(args, "lan", False),
            restart=getattr(args, "restart", None),
            hardware=hw,
            memory_limit_mib=mem_limit_mib,
            webui_config_path=webui_cfg_path,
            no_webui=no_webui,
        )
        image_label = tcfg["image"]

    print(f"Creating and starting '{name}' ({image_label})...")
    wait_for_port_free("0.0.0.0" if getattr(args, "lan", False) else args.host, args.port)  # noqa: S104
    run_cmd(cmd)
    _wait_healthy_or_die(name, args.host, args.port, timeout=_health_timeout_for(target, args))
    print(f"Container '{name}' ({target}) started on http://{args.host}:{args.port}")
    if tcfg["engine"] == "radiance" or not bool(getattr(args, "no_webui", False) or get_llama_no_webui(cfg)):
        print(f"Web UI: {engine_webui_url(args.host, args.port, tcfg['engine'])}")


def _wait_healthy_or_die(name: str, host: str, port: int, timeout: float = 30.0) -> None:
    """Poll `/health` until ready; fail fast with logs if the container exits or times out."""
    print(f"Waiting for server health on http://{host}:{port}...")
    exited = False

    def _is_running() -> bool:
        nonlocal exited
        info = container_info(name)
        running = bool(info and info.get("State", {}).get("Running"))
        if not running:
            exited = True
        return running

    if not wait_for_server(host, port, timeout=timeout, is_alive=_is_running):
        if exited:
            print(f"error: '{name}' exited before becoming healthy", file=sys.stderr)
        else:
            print(f"error: '{name}' did not become healthy within {int(timeout)}s", file=sys.stderr)
        print_container_logs(name)
        sys.exit(1)


def cmd_create(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    _do_create(args, target)


def _use_target(args: argparse.Namespace, target: str, *, check_missing: bool = True) -> None:
    """Switch to `target`: handle missing models, stop other engines if idle, start or create."""
    tcfg = TARGETS[target]
    name = tcfg["container"]
    info = container_info(name)

    # Always refresh generated config (respecting presets.ini mtime guard unless --parallel/--force-render).
    cfg, _ = _prepare_target_config(target, args, force_render=getattr(args, "force_render", False))

    if info and info.get("State", {}).get("Running") and not getattr(args, "replace", False):
        # Already running! If --parallel was explicitly passed on Radiance, apply live.
        eff_port = (host_ports_from_info(info) or [args.port])[0]
        if getattr(args, "parallel", None) is not None and tcfg["engine"] == "radiance":
            set_radiance_parallel(args.host, eff_port, args.parallel)
            print(f"'{name}' is already running; updated live max-in-flight to {args.parallel}.")
        else:
            print(f"'{name}' ({target}) is already running on http://{args.host}:{eff_port}.")
        return

    if check_missing and cfg is not None:
        res = handle_missing_models_for_target(target, cfg, args)
        if res.action == "exit_clean":
            return
        if res.action == "switch_target" and res.target:
            _use_target(args, res.target, check_missing=False)
            return

    if not info or getattr(args, "replace", False):
        _do_create(args, target, check_missing=False)
        return

    # Container exists but is stopped: stop any other running engine (idle-gated), then start.
    stop_other_running_targets(target, args.host, args.port, force=getattr(args, "force", False))
    eff_port = (host_ports_from_info(info) or [args.port])[0]
    wait_for_port_free(args.host, eff_port)
    run_cmd([get_runtime(), "start", name])
    _wait_healthy_or_die(name, args.host, eff_port, timeout=_health_timeout_for(target, args))
    print(f"Started '{name}' ({target}) on http://{args.host}:{eff_port}")


def cmd_use(args: argparse.Namespace) -> None:
    """One-command engine switcher: stop other engines if idle, start (or create) target."""
    _ensure_first_run_memory_setup(args)
    target = resolve_target(args.target)
    _use_target(args, target, check_missing=True)


def cmd_start(args: argparse.Namespace) -> None:
    """Start target container (stopping other engines if idle; auto-creating if missing when --create)."""
    _ensure_first_run_memory_setup(args)
    target = resolve_target(args.target)
    name = TARGETS[target]["container"]
    info = container_info(name)
    if not info:
        if getattr(args, "auto_create", True):
            _do_create(args, target, check_missing=True)
            return
        die(f"container '{name}' does not exist; run `llama-handler create {target}` or `use {target}` first")

    cfg, _ = _prepare_target_config(target, args)
    if cfg is not None:
        res = handle_missing_models_for_target(target, cfg, args)
        if res.action == "exit_clean":
            return
        if res.action == "switch_target" and res.target:
            _use_target(args, res.target, check_missing=False)
            return

    stop_other_running_targets(target, args.host, args.port, force=getattr(args, "force", False))
    eff_port = (host_ports_from_info(info) or [args.port])[0]
    wait_for_port_free(args.host, eff_port)
    run_cmd([get_runtime(), "start", name])
    _wait_healthy_or_die(name, args.host, eff_port, timeout=_health_timeout_for(target, args))
    print(f"Started '{name}' ({target}) on http://{args.host}:{eff_port}")


def cmd_stop(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    tcfg = TARGETS[target]
    name = tcfg["container"]
    info = container_info(name)
    if not info:
        die(f"container '{name}' does not exist")
    if info.get("State", {}).get("Running") and not getattr(args, "force", False):
        eff_port = (host_ports_from_info(info) or [args.port])[0]
        busy = check_engine_busy(args.host, eff_port, tcfg["engine"])
        if busy.busy:
            detail_str = "; ".join(busy.details) if busy.details else f"{busy.in_flight} active request(s)"
            print(f"Warning: '{name}' is currently BUSY ({detail_str}).", file=sys.stderr)
            die(f"refusing to stop busy container '{name}' (pass --force to stop anyway)")
    run_cmd([get_runtime(), "stop", name])
    print(f"Stopped '{name}'")


def cmd_restart(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    tcfg = TARGETS[target]
    name = tcfg["container"]
    info = container_info(name)
    if not info:
        die(f"container '{name}' does not exist; run `llama-handler create {target}` first")
    _prepare_target_config(target, args, warn_missing=True)
    if info.get("State", {}).get("Running") and not getattr(args, "force", False):
        eff_port = (host_ports_from_info(info) or [args.port])[0]
        busy = check_engine_busy(args.host, eff_port, tcfg["engine"])
        if busy.busy:
            detail_str = "; ".join(busy.details) if busy.details else f"{busy.in_flight} active request(s)"
            print(f"Warning: '{name}' is currently BUSY ({detail_str}).", file=sys.stderr)
            die(f"refusing to restart busy container '{name}' (pass --force to restart anyway)")
    run_cmd([get_runtime(), "restart", name])
    eff_port = (host_ports_from_info(info) or [args.port])[0]
    _wait_healthy_or_die(name, args.host, eff_port, timeout=_health_timeout_for(target, args))
    print(f"Restarted '{name}' ({target}) on http://{args.host}:{eff_port}")


def cmd_remove(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    name = TARGETS[target]["container"]
    if not container_exists(name):
        die(f"container '{name}' does not exist")
    run_cmd([get_runtime(), "rm", "-f", name])
    print(f"Removed '{name}'")


def cmd_logs(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    name = TARGETS[target]["container"]
    if not container_exists(name):
        die(f"container '{name}' does not exist")
    cmd = [get_runtime(), "logs"]
    if args.follow:
        cmd.append("--follow")
    cmd.extend(["--tail", str(args.tail), name])
    try:
        run_cmd(cmd)
    except KeyboardInterrupt:
        sys.exit(130)


def _ignored_update_replay_flags(args: argparse.Namespace) -> list[str]:
    """Return rebuild-only CLI flags explicitly passed on `update` without `--reset-args`."""
    ignored: list[str] = []
    if getattr(args, "parallel", None) is not None:
        ignored.append("--parallel")
    if getattr(args, "models_max", None) is not None:
        ignored.append("--models-max")
    if getattr(args, "memory_margin", None) is not None:
        ignored.append("--memory-margin")
    if getattr(args, "max_ram_gb", None) is not None:
        ignored.append("--max-ram-gb")
    if getattr(args, "lan", False):
        ignored.append("--lan")
    if getattr(args, "allow_keyless_lan", False):
        ignored.append("--allow-keyless-lan")
    if getattr(args, "restart", None) is not None:
        ignored.append("--restart")
    if getattr(args, "gpu", None) is not None:
        ignored.append("--gpu")
    if getattr(args, "seccomp", None) is not None:
        ignored.append("--seccomp")
    if getattr(args, "no_webui", False):
        ignored.append("--no-webui")
    if getattr(args, "extra", None):
        ignored.append("--extra")
    if getattr(args, "port", DEFAULT_PORT) != DEFAULT_PORT:
        ignored.append("--port")
    return ignored


def cmd_update(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    tcfg = TARGETS[target]
    name = tcfg["container"]
    cfg = _maybe_load_config(args, required=(tcfg["engine"] == "radiance"))
    image = get_radiance_image(cfg) if tcfg["engine"] == "radiance" else tcfg["image"]

    rt = get_runtime()
    info = container_info(name)
    saved_cmd: list[str] | None = None
    if info:
        create_cmd = info.get("Config", {}).get("CreateCommand")
        if isinstance(create_cmd, list) and create_cmd and Path(create_cmd[0]).name == rt:
            saved_cmd = create_cmd

    if saved_cmd and not args.reset_args:
        ignored = _ignored_update_replay_flags(args)
        if ignored:
            print(
                f"Warning: replaying saved container arguments; ignoring rebuild-only flag(s): "
                f"{', '.join(ignored)} (pass --reset-args to rebuild '{name}' with these flags).",
                file=sys.stderr,
            )

    if not saved_cmd or args.reset_args:
        _prepare_target_config(target, args, force_render=True)

    print(f"Pulling latest image '{image}'...")
    run_cmd([rt, "pull", image])

    stop_other_running_targets(target, args.host, args.port, force=getattr(args, "force", False))

    if info:
        print(f"Removing old container '{name}'...")
        run_cmd([rt, "rm", "-f", name])

    if saved_cmd and not args.reset_args:
        print(f"Recreating '{name}' with previous arguments...")
        prev_port = (host_ports_from_info(info) if info else []) or [args.port]
        wait_for_port_free(args.host, prev_port[0])
        run_cmd(saved_cmd)
        new_info = container_info(name)
        eff_port = (host_ports_from_info(new_info) if new_info else []) or [args.port]
        probe_port = eff_port[0]
    else:
        args.replace = False
        _do_create(args, target)
        return

    _wait_healthy_or_die(name, args.host, probe_port, timeout=_health_timeout_for(target, args))
    print(f"Updated and started '{name}' ({target})")
