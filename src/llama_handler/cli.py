"""CLI argument parser, command handlers, and generated capabilities overview."""

from __future__ import annotations

import argparse
import contextlib
import importlib.resources
import json
import os
import sys
from pathlib import Path
from typing import Any

from llama_handler import __version__
from llama_handler.common import (
    ALL_TARGET_CHOICES,
    DEFAULT_CONFIG_PATH,
    DEFAULT_HEALTH_TIMEOUT,
    DEFAULT_HF_CACHE,
    DEFAULT_HOST,
    DEFAULT_METRICS_DIR,
    DEFAULT_PORT,
    DEFAULT_PRESET_REL,
    DEFAULT_RADIANCE_API_KEY_ENV,
    DEFAULT_RUNTIME,
    ENV_VARS,
    TARGETS,
    die,
    resolve_target,
    run_cmd,
)
from llama_handler.config import (
    MasterConfig,
    get_radiance_image,
    has_memory_reserves_configured,
    load_master_config,
    prompt_memory_reserves,
    render_presets_ini,
    render_radiance_yaml,
    save_memory_reserves_to_yaml,
    scan_hf_cache,
)
from llama_handler.container import (
    build_llama_create_cmd,
    build_radiance_create_cmd,
    container_exists,
    container_info,
    get_runtime,
    host_ports_from_info,
    image_name_from_info,
    preflight_port_and_engine,
    print_container_logs,
    set_runtime_override,
    stop_other_running_targets,
    wait_for_port_free,
)
from llama_handler.engines import (
    check_engine_busy,
    fetch_models_raw,
    get_radiance_api_key,
    load_model,
    normalize_models,
    resolve_model,
    set_radiance_parallel,
    unload_model,
    wait_for_server,
)
from llama_handler.hardware import (
    DEFAULT_MIN_VRAM_FREE_MIB,
    PROFILES,
    MemoryReserves,
    detect_hardware,
    profile_as_dict,
)
from llama_handler.hf import start_hf_download
from llama_handler.http_client import api_url
from llama_handler.metrics import collect_metrics

# ---------------------------------------------------------------------------
# Helpers for loading / rendering config on demand
# ---------------------------------------------------------------------------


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
                f"Rendered llama.cpp presets: {preset_path} (profile={cfg.hardware.name}, parallel={cfg.parallel})"
            )
        return cfg, preset_path

    # Legacy fallback when no master YAML exists yet: require presets.ini on disk.
    preset_path = Path(args.hf_cache).expanduser().resolve() / args.preset_file
    if not preset_path.is_file():
        die(
            f"preset file not found: {preset_path} (and no master config at {args.config}; "
            "run `llama-handler config init`)"
        )
    return None, preset_path


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def cmd_capabilities(args: argparse.Namespace) -> None:
    """Generate the overview directly from the argparse tree so it cannot drift."""
    parser = build_parser()
    sub_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    if args.target:
        subparser = sub_action._name_parser_map.get(args.target)
        if subparser is None:
            die(f"unknown command '{args.target}'; run `llama-handler capabilities` for the list")
        print(subparser.format_help(), end="")
        return

    print(f"llama-handler {__version__} capabilities:")
    print()
    print("Targets (containers / engines):")
    print("  llama-rocm (alias: rocm)         llama.cpp server on ROCm (/dev/kfd + /dev/dri)")
    print("  llama-vulkan (alias: vulkan)     llama.cpp server on Vulkan (/dev/dri)")
    print("  radiance                         Radiance multi-model fleet on ROCm (/dev/kfd + /dev/dri)")
    print()
    print("Commands:")
    help_by_dest = {a.dest: a.help for a in sub_action._choices_actions}
    printed: set[int] = set()
    for name, sub in sub_action._name_parser_map.items():
        if id(sub) in printed:
            continue
        printed.add(id(sub))
        aliases = [n for n, s in sub_action._name_parser_map.items() if s is sub and n != name]
        label = name + (f" ({', '.join(aliases)})" if aliases else "")
        print(f"  {label:<32} {help_by_dest.get(name) or ''}")
    print()
    print("Global options (usable before or after the subcommand):")
    for action in parser._actions:
        if not action.option_strings or isinstance(action, argparse._SubParsersAction):
            continue
        if action.dest in {"help", "version"}:
            continue
        print(f"  {'/'.join(action.option_strings):<32} {action.help or ''}")
    print()
    print("Environment variables (defaults for matching global options):")
    for name, default, desc in ENV_VARS:
        print(f"  {name:<26} default: {default}  ({desc})")


def cmd_hardware(args: argparse.Namespace) -> None:
    cfg = _maybe_load_config(args, required=False)
    override = getattr(args, "hardware_profile", None)
    if override is None and cfg is not None:
        hw = cfg.hardware
    else:
        try:
            hw = detect_hardware(override)
        except ValueError as exc:
            die(str(exc))

    if args.json:
        print(json.dumps(profile_as_dict(hw), indent=2))
        return

    print(f"Hardware profile: {hw.name}")
    print(f"  Description:      {hw.label}")
    print(f"  GFX target:       {hw.gfx_target or 'unknown'}")
    print(f"  Unified memory:   {'yes (APU)' if hw.unified_memory else 'no (discrete VRAM)'}")
    if hw.vram_mib is not None:
        print(f"  VRAM detected:    {hw.vram_mib} MiB ({hw.vram_mib / 1024:.1f} GiB)")
    if hw.ram_mib is not None:
        print(f"  System RAM:       {hw.ram_mib} MiB ({hw.ram_mib / 1024:.1f} GiB)")
    print(f"  Default parallel: {hw.default_parallel}")
    print(f"  Radiance headroom:{hw.radiance_gpu_headroom_mib} MiB  (placement: {hw.radiance_placement})")
    if hw.llama_extra_env:
        env_s = ", ".join(f"{k}={v}" for k, v in hw.llama_extra_env.items())
        print(f"  llama ROCm env:   {env_s}")
    if hw.notes:
        print("  Notes:")
        for note in hw.notes:
            print(f"    - {note}")


def cmd_status(args: argparse.Namespace) -> None:
    rt = get_runtime()
    print(f"Containers (runtime: {rt}):")
    for target, cfg in TARGETS.items():
        name = cfg["container"]
        info = container_info(name)
        if not info:
            print(f"  {target:<13}  {name:<13}  not created  ({cfg['image']})")
            continue
        state = info.get("State", {}).get("Status", "unknown")
        image = image_name_from_info(info, cfg["image"])
        ports = host_ports_from_info(info)
        port_note = f"  ports: {', '.join(map(str, ports))}" if ports else ""
        print(f"  {target:<13}  {name:<13}  {state:<11}  ({image}){port_note}")
    eff_port, engine = preflight_port_and_engine(args.host, args.port)
    print(f"\nServer ({api_url(args.host, eff_port, '')}):")
    if engine is None:
        print("  unreachable")
        return

    raw = fetch_models_raw(args.host, eff_port, engine)
    models = normalize_models(raw, engine)
    active_states = {"loaded", "resident"}
    warm_states = {"sleeping", "parked"}
    active = [m.id for m in models if m.status in active_states]
    warm = [m for m in models if m.status in warm_states]
    busy = check_engine_busy(args.host, eff_port, engine)

    busy_str = f", BUSY ({busy.in_flight} in-flight)" if busy.busy else ", idle"
    warm_str = f", {len(warm)} sleeping/parked" if warm else ""
    print(
        f"  reachable [{engine}] ({len(models)} models available, {len(active)} active{warm_str}{busy_str})"
    )
    for mid in active:
        print(f"  active:   {mid}")
    for m in warm:
        print(f"  {m.status:<8}: {m.id}")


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


def _do_create(args: argparse.Namespace, target: str) -> None:
    _ensure_first_run_memory_setup(args)
    tcfg = TARGETS[target]
    name = tcfg["container"]
    cfg, generated_path = _prepare_target_config(
        target, args, force_render=getattr(args, "force_render", False)
    )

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
        )
        image_label = tcfg["image"]

    print(f"Creating and starting '{name}' ({image_label})...")
    wait_for_port_free("0.0.0.0" if getattr(args, "lan", False) else args.host, args.port)  # noqa: S104
    run_cmd(cmd)
    _wait_healthy_or_die(name, args.host, args.port, timeout=_health_timeout_for(target, args))
    print(f"Container '{name}' ({target}) started on http://{args.host}:{args.port}")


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


def cmd_use(args: argparse.Namespace) -> None:
    """One-command engine switcher: stop other engines if idle, start (or create) target."""
    _ensure_first_run_memory_setup(args)
    target = resolve_target(args.target)
    tcfg = TARGETS[target]
    name = tcfg["container"]
    info = container_info(name)

    # Always refresh generated config (respecting presets.ini mtime guard unless --parallel/--force-render).
    _prepare_target_config(target, args, force_render=getattr(args, "force_render", False))

    if info and info.get("State", {}).get("Running") and not getattr(args, "replace", False):
        # Already running! If --parallel was explicitly passed on Radiance, apply live.
        eff_port = (host_ports_from_info(info) or [args.port])[0]
        if getattr(args, "parallel", None) is not None and tcfg["engine"] == "radiance":
            set_radiance_parallel(args.host, eff_port, args.parallel)
            print(f"'{name}' is already running; updated live max-in-flight to {args.parallel}.")
        else:
            print(f"'{name}' ({target}) is already running on http://{args.host}:{eff_port}.")
        return

    if not info or getattr(args, "replace", False):
        _do_create(args, target)
        return

    # Container exists but is stopped: stop any other running engine (idle-gated), then start.
    stop_other_running_targets(target, args.host, args.port, force=getattr(args, "force", False))
    eff_port = (host_ports_from_info(info) or [args.port])[0]
    wait_for_port_free(args.host, eff_port)
    run_cmd([get_runtime(), "start", name])
    _wait_healthy_or_die(name, args.host, eff_port, timeout=_health_timeout_for(target, args))
    print(f"Started '{name}' ({target}) on http://{args.host}:{eff_port}")


def cmd_start(args: argparse.Namespace) -> None:
    """Start target container (stopping other engines if idle; auto-creating if missing when --create)."""
    _ensure_first_run_memory_setup(args)
    target = resolve_target(args.target)
    name = TARGETS[target]["container"]
    info = container_info(name)
    if not info:
        if getattr(args, "auto_create", True):
            _do_create(args, target)
            return
        die(f"container '{name}' does not exist; run `llama-handler create {target}` or `use {target}` first")

    _prepare_target_config(target, args)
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
    _prepare_target_config(target, args)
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


def cmd_metrics(args: argparse.Namespace) -> None:
    """Aggregate llama.cpp and Radiance container logs into Parquet performance metrics."""
    targets = [resolve_target(args.target)] if args.target else None
    cfg = _maybe_load_config(args, required=False)
    hf_cache = Path(args.hf_cache).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    result = collect_metrics(
        targets=targets,
        metrics_dir=out_dir,
        full=args.full,
        master_config=cfg,
        hf_cache=hf_cache,
        hardware_override=getattr(args, "hardware_profile", None),
    )

    if args.json:
        print(
            json.dumps(
                {
                    "output_path": str(result.output_path) if result.output_path else None,
                    "mode": "full" if result.full else "incremental",
                    "collected_at_utc": result.collected_at_utc.isoformat(),
                    "total_rows": result.total_rows,
                    "request_rows": result.request_rows,
                    "error_rows": result.error_rows,
                    "per_target_counts": result.per_target_counts,
                    "config_files": [str(p) for p in result.config_files],
                },
                indent=2,
            )
        )
        return

    if result.output_path is None:
        scope = ", ".join(result.per_target_counts.keys()) or "none"
        print(f"No new completed requests or errors found (checked targets: {scope}).")
        return

    mode_label = "full dump" if result.full else "incremental"
    print(
        f"Wrote {result.total_rows} rows ({result.request_rows} requests, {result.error_rows} errors) [{mode_label}]:"
    )
    print(f"  Parquet: {result.output_path}")
    for t, count in result.per_target_counts.items():
        if count:
            print(f"  {t:<13}: {count} rows")
    for cfg_path in result.config_files:
        print(f"  Config:  {cfg_path}")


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


# ---------------------------------------------------------------------------
# Model commands (unified across llama.cpp & Radiance)
# ---------------------------------------------------------------------------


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
        _prepare_target_config(target_hint, args)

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
        eng = ",".join(s.engines)
        qnote = f"  [{', '.join(s.quant_tags)}]" if s.quant_tags else ""
        print(f"{s.kind:<10}  {eng:<26}  {s.repo_id}{qnote}")


def cmd_load(args: argparse.Namespace) -> None:
    eff_port, engine = _require_live_engine(args)
    models = normalize_models(fetch_models_raw(args.host, eff_port, engine), engine)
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
    _prepare_target_config(target_hint, args, force_render=getattr(args, "force_render", False))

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
            "Reloaded presets.ini on running llama-server (reload active model for new slot count to take effect)."
        )


# ---------------------------------------------------------------------------
# Config subcommands: init / render / scan / show
# ---------------------------------------------------------------------------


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
    action = args.config_action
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
        print(f"radiance.yaml:    {cfg.radiance_config_path}")
        models = cfg.raw.get("models") or {}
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
        if which in {"all", "llama"}:
            p, wrote = render_presets_ini(cfg, force=args.force, parallel_forced=parallel_forced)
            note = (
                "written"
                if wrote
                else "up-to-date (presets.ini newer than master YAML; use --force to overwrite)"
            )
            print(f"presets.ini:   {p} ({note})")
        if which in {"all", "radiance"}:
            api_key_env = DEFAULT_RADIANCE_API_KEY_ENV if get_radiance_api_key() else None
            p, wrote = render_radiance_yaml(
                cfg,
                port=args.port,
                lan=getattr(args, "lan", False),
                api_key_env=api_key_env,
                force=args.force,
                parallel_forced=parallel_forced,
            )
            note = "written" if wrote else "up-to-date"
            print(f"radiance.yaml: {p} ({note})")
        return


# ---------------------------------------------------------------------------
# Argparse tree
# ---------------------------------------------------------------------------


def _common_parser(suppress_defaults: bool = False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)

    def d(value: Any) -> Any:
        return argparse.SUPPRESS if suppress_defaults else value

    p.add_argument("--host", default=d(DEFAULT_HOST), help=f"Server API host (default: {DEFAULT_HOST})")
    p.add_argument(
        "--port",
        type=int,
        default=d(DEFAULT_PORT),
        help=f"Server API / container port (default: {DEFAULT_PORT})",
    )
    p.add_argument(
        "--hf-cache",
        default=d(DEFAULT_HF_CACHE),
        help=f"Host Hugging Face cache directory (default: {DEFAULT_HF_CACHE})",
    )
    p.add_argument(
        "--preset-file",
        default=d(DEFAULT_PRESET_REL),
        help=f"Preset filename inside HF cache (default: {DEFAULT_PRESET_REL})",
    )
    p.add_argument(
        "--config",
        default=d(DEFAULT_CONFIG_PATH),
        help=f"Master models-config.yaml path (default: {DEFAULT_CONFIG_PATH})",
    )
    p.add_argument(
        "--hardware-profile",
        choices=["auto", *sorted(PROFILES.keys())],
        default=d(None),
        help="Override hardware profile (auto, r9700, strix-halo, generic)",
    )
    p.add_argument(
        "--runtime",
        choices=["auto", "podman", "docker"],
        default=d(DEFAULT_RUNTIME),
        help=f"Container runtime (default: {DEFAULT_RUNTIME}; podman preferred, docker fallback)",
    )
    return p


def _add_create_flags(p: argparse.ArgumentParser, *, is_update: bool = False) -> None:
    suffix = " when rebuilding" if is_update else ""
    p.add_argument(
        "--parallel",
        "-P",
        type=int,
        default=None,
        help=f"Client parallelism (llama `parallel` / Radiance `max-num-seqs`; default from hardware profile){suffix}",
    )
    p.add_argument(
        "--models-max",
        type=int,
        default=None if is_update else 1,
        help=f"llama.cpp max models loaded simultaneously (default: 1){suffix}",
    )
    p.add_argument(
        "--memory-margin",
        type=int,
        default=None,
        help=f"llama.cpp --models-memory-margin in MiB (default: hardware.min_vram_free_mib on discrete GPUs; 0 to disable){suffix}",
    )
    p.add_argument(
        "--max-ram-gb",
        type=float,
        default=None,
        help=f"Override container RAM limit in GiB (0 = unlimited; default from models-config.yaml){suffix}",
    )
    p.add_argument("--lan", action="store_true", help=f"Bind 0.0.0.0 instead of 127.0.0.1{suffix}")
    p.add_argument(
        "--allow-keyless-lan",
        action="store_true",
        help="Allow Radiance --lan without RADIANCE_API_KEY (trusted LAN only!)",
    )
    p.add_argument(
        "--restart",
        nargs="?",
        const="unless-stopped",
        default=None,
        choices=["always", "on-failure", "no", "unless-stopped"],
        help=f"Container restart policy (bare --restart implies unless-stopped){suffix}",
    )
    p.add_argument("--gpu", default=None, help="Radiance ROCR_VISIBLE_DEVICES card index (e.g. 0)")
    p.add_argument(
        "--seccomp",
        default=None,
        help="Radiance seccomp profile: unconfined, bundled, or absolute JSON path",
    )
    p.add_argument(
        "--extra",
        action="append",
        default=[],
        help=f"Extra engine CLI flag; spaces are split into separate args (repeatable){suffix}",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Force-stop another running container even if it has active requests",
    )
    p.add_argument(
        "--force-render",
        action="store_true",
        help="Regenerate presets.ini / radiance.yaml even if newer than master YAML",
    )
    p.add_argument(
        "--health-timeout",
        type=float,
        default=None,
        help="Post-start /health gate timeout in seconds (default: 30s llama, 45s radiance)",
    )


def build_parser() -> argparse.ArgumentParser:
    common = _common_parser(suppress_defaults=True)
    parser = argparse.ArgumentParser(
        prog="llama-handler",
        description="Manage llama.cpp (ROCm/Vulkan) and Radiance containers and live model fleets.",
        parents=[_common_parser()],
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    p_cap = sub.add_parser(
        "capabilities", aliases=["caps", "help-all"], parents=[common], help="List all CLI capabilities"
    )
    p_cap.add_argument("target", nargs="?", help="Show full help for one command instead of the overview")
    p_cap.set_defaults(func=cmd_capabilities)

    p_hw = sub.add_parser(
        "hardware",
        aliases=["hw"],
        parents=[common],
        help="Show detected AMD GPU profile (R9700 / Strix Halo)",
    )
    p_hw.add_argument("--json", action="store_true", help="Print hardware profile as JSON")
    p_hw.set_defaults(func=cmd_hardware)

    p_stat = sub.add_parser(
        "status",
        parents=[common],
        help="Show all containers (llama-rocm, llama-vulkan, radiance) and live server status",
    )
    p_stat.set_defaults(func=cmd_status)

    p_use = sub.add_parser(
        "use",
        aliases=["switch"],
        parents=[common],
        help="Switch to llama-rocm, llama-vulkan, or radiance (stops other engine if idle, creates if needed)",
    )
    p_use.add_argument(
        "target",
        choices=ALL_TARGET_CHOICES,
        help="Target engine (llama-rocm, llama-vulkan, radiance; aliases: rocm, vulkan)",
    )
    p_use.add_argument("--replace", action="store_true", help="Recreate target container from scratch")
    _add_create_flags(p_use)
    p_use.set_defaults(func=cmd_use)

    p_create = sub.add_parser(
        "create", parents=[common], help="Create and start a llama-rocm, llama-vulkan, or radiance container"
    )
    p_create.add_argument(
        "target",
        choices=ALL_TARGET_CHOICES,
        help="Target engine (llama-rocm, llama-vulkan, radiance; aliases: rocm, vulkan)",
    )
    p_create.add_argument(
        "--replace", action="store_true", help="Remove existing target container before creating"
    )
    _add_create_flags(p_create)
    p_create.set_defaults(func=cmd_create)

    p_start = sub.add_parser(
        "start",
        parents=[common],
        help="Start target container (stops other engine if idle; auto-creates if missing)",
    )
    p_start.add_argument("target", choices=ALL_TARGET_CHOICES, help="Target engine")
    p_start.add_argument(
        "--no-create",
        dest="auto_create",
        action="store_false",
        help="Fail instead of creating if container does not exist",
    )
    _add_create_flags(p_start)
    p_start.set_defaults(func=cmd_start)

    p_stop = sub.add_parser(
        "stop", parents=[common], help="Stop a running container (refuses if busy unless --force)"
    )
    p_stop.add_argument("target", choices=ALL_TARGET_CHOICES, help="Target engine")
    p_stop.add_argument("--force", action="store_true", help="Stop even if requests are in flight")
    p_stop.set_defaults(func=cmd_stop)

    p_restart = sub.add_parser(
        "restart", parents=[common], help="Restart an existing container (refuses if busy unless --force)"
    )
    p_restart.add_argument("target", choices=ALL_TARGET_CHOICES, help="Target engine")
    p_restart.add_argument("--force", action="store_true", help="Restart even if requests are in flight")
    p_restart.add_argument(
        "--health-timeout",
        type=float,
        default=None,
        help="Post-restart /health gate timeout in seconds (default: 30s llama, 45s radiance)",
    )
    p_restart.set_defaults(func=cmd_restart)

    p_remove = sub.add_parser("remove", aliases=["rm"], parents=[common], help="Remove an existing container")
    p_remove.add_argument("target", choices=ALL_TARGET_CHOICES, help="Target engine")
    p_remove.set_defaults(func=cmd_remove)

    p_logs = sub.add_parser("logs", parents=[common], help="Show container logs (--follow to stream)")
    p_logs.add_argument("target", choices=ALL_TARGET_CHOICES, help="Target engine")
    p_logs.add_argument("--tail", type=int, default=50, help="Number of recent lines to show (default: 50)")
    p_logs.add_argument("--follow", "-f", action="store_true", help="Stream logs until interrupted")
    p_logs.set_defaults(func=cmd_logs)

    p_metrics = sub.add_parser(
        "metrics",
        parents=[common],
        help="Aggregate llama.cpp and Radiance container logs into Parquet performance metrics",
    )
    p_metrics.add_argument(
        "target",
        nargs="?",
        choices=ALL_TARGET_CHOICES,
        default=None,
        help="Optional single target to collect (default: all existing managed containers)",
    )
    p_metrics.add_argument(
        "--out",
        default=DEFAULT_METRICS_DIR,
        help=f"Output directory for Parquet files & config snapshots (default: {DEFAULT_METRICS_DIR})",
    )
    p_metrics.add_argument(
        "--full",
        action="store_true",
        help="Write a full dump from earliest logs to now (`inference_metrics_full_<UTC>.parquet`, excluded from incremental watermarks)",
    )
    p_metrics.add_argument("--json", action="store_true", help="Print collection summary as JSON")
    p_metrics.set_defaults(func=cmd_metrics)

    p_upd = sub.add_parser("update", parents=[common], help="Pull latest image and recreate target container")
    p_upd.add_argument("target", choices=ALL_TARGET_CHOICES, help="Target engine")
    p_upd.add_argument(
        "--reset-args",
        action="store_true",
        help="Rebuild from current flags/config instead of replaying saved CreateCommand",
    )
    _add_create_flags(p_upd, is_update=True)
    p_upd.set_defaults(func=cmd_update)

    p_models = sub.add_parser(
        "models",
        aliases=["list", "ls"],
        parents=[common],
        help="List models on active engine, `--scan` HF cache, or `models add <owner/repo>`",
    )
    p_models.add_argument(
        "action",
        nargs="?",
        choices=["add"],
        default=None,
        help="Optional action: `add` to download a model repo from Hugging Face in the background",
    )
    p_models.add_argument(
        "repo",
        nargs="?",
        default=None,
        help="Hugging Face repo ID (`owner/repo`) for `models add`",
    )
    p_models.add_argument(
        "--include",
        action="append",
        default=[],
        help="Glob pattern to include when downloading via `models add` (repeatable)",
    )
    p_models.add_argument(
        "--revision",
        default=None,
        help="Git revision (branch/tag/commit) for `models add`",
    )
    p_models.add_argument(
        "--reload", action="store_true", help="Reload presets.ini / radiance.yaml before listing"
    )
    p_models.add_argument(
        "--scan", action="store_true", help="Scan HF cache directory instead of querying live server"
    )
    p_models.add_argument("--json", action="store_true", help="Print raw JSON output")
    p_models.set_defaults(func=cmd_models)
    p_load = sub.add_parser(
        "load", parents=[common], help="Load a model by number or ID on the active engine"
    )
    p_load.add_argument("target", help="Model number (from `models`) or exact model ID")
    p_load.add_argument("--no-wait", action="store_true", help="Return immediately without waiting for load")
    p_load.add_argument("--timeout", type=float, default=180.0, help="Wait timeout in seconds (default: 180)")
    p_load.set_defaults(func=cmd_load)

    p_unload = sub.add_parser(
        "unload", parents=[common], help="Unload (or --park on Radiance) a model by number or ID"
    )
    p_unload.add_argument("target", help="Model number (from `models`) or exact model ID")
    p_unload.add_argument(
        "--park", action="store_true", help="Radiance only: park model in host RAM instead of full unload"
    )
    p_unload.add_argument("--no-wait", action="store_true", help="Return immediately without waiting")
    p_unload.add_argument("--timeout", type=float, default=60.0, help="Wait timeout in seconds (default: 60)")
    p_unload.set_defaults(func=cmd_unload)

    p_reload = sub.add_parser(
        "reload",
        parents=[common],
        help="Re-render & reload config on active engine, or cycle a specific model",
    )
    p_reload.add_argument(
        "target", nargs="?", default=None, help="Optional model number or ID to unload + reload + load"
    )
    p_reload.add_argument("--no-wait", action="store_true", help="Return immediately after triggering load")
    p_reload.add_argument(
        "--timeout", type=float, default=180.0, help="Wait timeout in seconds (default: 180)"
    )
    p_reload.add_argument(
        "--force-render",
        action="store_true",
        help="Force regeneration even if presets.ini is newer than YAML",
    )
    p_reload.set_defaults(func=cmd_reload)

    p_par = sub.add_parser(
        "parallel",
        parents=[common],
        help="Set client parallelism live (Radiance) or re-render presets.ini (llama.cpp)",
    )
    p_par.add_argument("count", type=int, help="Target concurrent client slots (e.g. 3 or 4)")
    p_par.add_argument(
        "model", nargs="?", default=None, help="Optional model ID/number (Radiance per-model cap)"
    )
    p_par.set_defaults(func=cmd_parallel)

    p_cfg = sub.add_parser(
        "config", parents=[common], help="Manage master models-config.yaml (init, memory, render, scan, show)"
    )
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=True)

    p_cfg_init = cfg_sub.add_parser(
        "init", parents=[common], help="Create ~/.config/llama-handler/models-config.yaml from skeleton"
    )
    p_cfg_init.add_argument("--force", action="store_true", help="Overwrite existing config file")
    p_cfg_init.add_argument(
        "--non-interactive", "-y", action="store_true", help="Accept defaults without interactive prompts"
    )
    p_cfg_init.add_argument(
        "--min-vram-gb", type=float, default=None, help="Discrete GPU VRAM reserve in GiB (default: 2)"
    )
    p_cfg_init.add_argument(
        "--min-ram-free-gb",
        type=float,
        default=None,
        help="Host RAM reserve for OS/apps in GiB (default: 16)",
    )
    p_cfg_init.add_argument(
        "--max-llm-ram-gb",
        type=float,
        default=None,
        help="Max host RAM for LLM containers in GiB (0 = unlimited, default: 32)",
    )
    p_cfg_init.set_defaults(func=cmd_config)

    p_cfg_mem = cfg_sub.add_parser(
        "memory",
        parents=[common],
        help="Configure desktop VRAM headroom and host RAM reserves/caps in models-config.yaml",
    )
    p_cfg_mem.add_argument(
        "--non-interactive", "-y", action="store_true", help="Apply CLI flags/defaults without prompting"
    )
    p_cfg_mem.add_argument(
        "--min-vram-gb", type=float, default=None, help="Discrete GPU VRAM reserve in GiB (default: 2)"
    )
    p_cfg_mem.add_argument(
        "--min-ram-free-gb",
        type=float,
        default=None,
        help="Host RAM reserve for OS/apps in GiB (default: 16)",
    )
    p_cfg_mem.add_argument(
        "--max-llm-ram-gb",
        type=float,
        default=None,
        help="Max host RAM for LLM containers in GiB (0 = unlimited, default: 32)",
    )
    p_cfg_mem.set_defaults(func=cmd_config)

    p_cfg_render = cfg_sub.add_parser(
        "render", parents=[common], help="Render presets.ini and/or radiance.yaml from master YAML"
    )
    p_cfg_render.add_argument(
        "--engine",
        choices=["all", "llama", "radiance"],
        default="all",
        help="Which config(s) to render (default: all)",
    )
    p_cfg_render.add_argument(
        "--parallel", "-P", type=int, default=None, help="Override parallelism for this render"
    )
    p_cfg_render.add_argument("--lan", action="store_true", help="Render Radiance server.host as 0.0.0.0")
    p_cfg_render.add_argument(
        "--force", action="store_true", help="Overwrite even if target is newer than master YAML"
    )
    p_cfg_render.set_defaults(func=cmd_config)

    p_cfg_scan = cfg_sub.add_parser(
        "scan", parents=[common], help="Scan HF cache and show discovered models and compatible engines"
    )
    p_cfg_scan.add_argument("--json", action="store_true", help="Print scan results as JSON")
    p_cfg_scan.set_defaults(func=cmd_config)

    p_cfg_show = cfg_sub.add_parser(
        "show", parents=[common], help="Show resolved master config paths, hardware profile, and models"
    )
    p_cfg_show.set_defaults(func=cmd_config)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    set_runtime_override(getattr(args, "runtime", None))
    try:
        args.func(args)
    except BrokenPipeError:
        # Clean exit when output is piped to `head`, `less`, etc.
        with contextlib.suppress(OSError):
            sys.stdout.close()
        os._exit(0)
