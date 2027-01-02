"""CLI handlers for container lifecycle commands."""

from __future__ import annotations

import argparse
import shlex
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
from llama_handler.config import (
    MasterConfig,
    get_container_network,
    get_cpu_performance_mode,
    get_llama_no_webui,
    get_llama_webui_settings,
    get_radiance_image,
)
from llama_handler.container import (
    build_llama_create_cmd,
    build_radiance_create_cmd,
    container_exists,
    container_info,
    find_running_targets,
    get_runtime,
    host_ports_from_info,
    image_name_from_info,
    print_container_logs,
    rewrite_create_command,
    stop_other_running_targets,
    wait_for_port_free,
)
from llama_handler.cpu_power import (
    activate_cpu_performance,
    report_cpu_power_result,
    restore_cpu_performance,
)
from llama_handler.engines import (
    check_engine_busy,
    engine_webui_url,
    fetch_models_raw,
    load_model,
    normalize_models,
    resolve_model,
    set_radiance_parallel,
    wait_for_server,
)
from llama_handler.hardware import DEFAULT_MIN_VRAM_FREE_MIB, detect_hardware
from llama_handler.images import pull_image_with_version_tag, short_image_id
from llama_handler.lifecycle import (
    container_log_command,
    lifecycle_create,
    lifecycle_remove,
    lifecycle_restart,
    lifecycle_start,
    lifecycle_stop,
)


def _resolve_model_selector_for_target(args: argparse.Namespace, target: str, selector: str) -> str:
    """Map a `models-config.yaml` key (e.g. `qwen4-35b-a3b-gguf`) to its engine model ID when applicable."""
    cfg = _maybe_load_config(args, required=False)
    if cfg is None:
        return selector
    models_map = cfg.raw.get("models")
    if not isinstance(models_map, dict) or selector not in models_map:
        return selector
    entry = models_map[selector]
    if not isinstance(entry, dict):
        return selector
    if TARGETS[target]["engine"] == "radiance":
        rad = entry.get("radiance")
        if isinstance(rad, dict) and rad.get("id"):
            return str(rad["id"])
    else:
        llama = entry.get("llama")
        if isinstance(llama, dict):
            return str(llama.get("preset_name") or llama.get("hf-repo") or selector)
    return selector


def _load_optional_model(args: argparse.Namespace, target: str, eff_port: int) -> None:
    """If an optional positional `[model]` was supplied to use/start/restart/create, load it."""
    model_arg = getattr(args, "model", None)
    if not model_arg:
        return
    engine = TARGETS[target]["engine"]
    selector = _resolve_model_selector_for_target(args, target, str(model_arg))
    live = normalize_models(fetch_models_raw(args.host, eff_port, engine), engine)
    chosen = resolve_model(live, selector)
    if chosen.status in {"loaded", "resident"}:
        print(f"Model already {chosen.status}: {chosen.id}")
        return
    print(f"Loading {chosen.id} on {engine}...")
    final = load_model(args.host, eff_port, engine, chosen.id)
    if final is not None:
        print(f"Model {chosen.id}: {final}")


def _activate_cpu_perf(cfg: MasterConfig | None) -> None:
    res = activate_cpu_performance(get_cpu_performance_mode(cfg))
    report_cpu_power_result(res, restoring=False)


def _restore_cpu_perf_if_idle() -> None:
    if find_running_targets():
        return
    res = restore_cpu_performance(other_running=False)
    report_cpu_power_result(res, restoring=True)


def _effective_hardware_override(args: argparse.Namespace) -> str | None:
    hw_override = getattr(args, "hardware_profile", None)
    if hw_override:
        return hw_override
    gpu_val = getattr(args, "gpu", None)
    if isinstance(gpu_val, str) and gpu_val.strip().lower() == "apu":
        return "strix-halo"
    return None


def _do_create(
    args: argparse.Namespace,
    target: str,
    *,
    check_missing: bool = True,
    start: bool = True,
    image_override: str | None = None,
) -> None:
    dry_run = bool(getattr(args, "dry_run", False))
    if not dry_run:
        _ensure_first_run_memory_setup(args)
    tcfg = TARGETS[target]
    name = tcfg["container"]
    hw_override = _effective_hardware_override(args)
    if hw_override and getattr(args, "hardware_profile", None) is None:
        args.hardware_profile = hw_override
    cfg, generated_path = _prepare_target_config(
        target, args, force_render=getattr(args, "force_render", False)
    )

    if check_missing and not dry_run and cfg is not None:
        res = handle_missing_models_for_target(target, cfg, args)
        if res.action == "exit_clean":
            return
        if res.action == "switch_target" and res.target:
            _use_target(args, res.target, check_missing=False)
            return

    if not dry_run and container_exists(name):
        if not args.replace:
            die(f"container '{name}' already exists (use --replace or `update {target}`)")
        print(f"Removing existing container '{name}'...")
        lifecycle_remove(name, runtime=get_runtime(), runner=run_cmd)

    if start and not dry_run:
        # Stop any other running engine container if idle; refuse with warning if busy.
        stop_other_running_targets(target, args.host, args.port, force=getattr(args, "force", False))

    container_network = get_container_network(cfg, getattr(args, "network", None))

    if tcfg["engine"] == "radiance":
        hw = cfg.hardware if cfg else detect_hardware(hw_override)
        mem_limit_mib = _effective_mem_limit_mib(args, cfg, hw, engine="radiance")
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
            start=start,
            image_override=image_override,
            network=container_network,
            dry_run=dry_run,
        )
        image_label = image_override or get_radiance_image(cfg)
    else:
        hw = cfg.hardware if cfg else detect_hardware(hw_override)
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
            start=start,
            image_override=image_override,
            gpu_index=getattr(args, "gpu", None),
            network=container_network,
        )
        image_label = image_override or tcfg["image"]

    if dry_run:
        action_lbl = "create+start" if start else "create (stopped)"
        print(f"[dry-run] {action_lbl} '{name}' ({target}, image: {image_label})")
        print(f"  Config:  {generated_path}")
        print(f"  Command: {shlex.join(cmd)}")
        if getattr(args, "model", None):
            print(f"  Model:   would load '{args.model}' after /health passes")
        return

    if not start:
        print(f"Creating '{name}' ({image_label}) in stopped state...")
        lifecycle_create(
            cmd,
            runtime=get_runtime(),
            name=name,
            image=image_label,
            restart=getattr(args, "restart", None),
            start=False,
            runner=run_cmd,
        )
        print(f"Updated '{name}' ({target}) in stopped state (run `llama-handler start {target}` to start).")
        return

    print(f"Creating and starting '{name}' ({image_label})...")
    wait_for_port_free("0.0.0.0" if getattr(args, "lan", False) else args.host, args.port)  # noqa: S104
    _activate_cpu_perf(cfg)
    lifecycle_create(
        cmd,
        runtime=get_runtime(),
        name=name,
        image=image_label,
        restart=getattr(args, "restart", None),
        start=start,
        runner=run_cmd,
    )
    _wait_healthy_or_die(name, args.host, args.port, timeout=_health_timeout_for(target, args))
    print(f"Container '{name}' ({target}) started on http://{args.host}:{args.port}")
    if tcfg["engine"] == "radiance" or not bool(getattr(args, "no_webui", False) or get_llama_no_webui(cfg)):
        print(f"Web UI: {engine_webui_url(args.host, args.port, tcfg['engine'])}")
    _load_optional_model(args, target, args.port)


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
        _restore_cpu_perf_if_idle()
        sys.exit(1)


def cmd_create(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    _do_create(args, target)


def _use_target(args: argparse.Namespace, target: str, *, check_missing: bool = True) -> None:
    """Switch to `target`: handle missing models, stop other engines if idle, start or create."""
    dry_run = bool(getattr(args, "dry_run", False))
    tcfg = TARGETS[target]
    name = tcfg["container"]
    info = container_info(name)

    # Always refresh generated config (respecting presets.ini mtime guard unless --parallel/--force-render).
    cfg, gen_path = _prepare_target_config(target, args, force_render=getattr(args, "force_render", False))

    if info and info.get("State", {}).get("Running") and not getattr(args, "replace", False):
        # Already running! If --parallel was explicitly passed on Radiance, apply live.
        eff_port = (host_ports_from_info(info) or [args.port])[0]
        if dry_run:
            print(f"[dry-run] '{name}' ({target}) is already running on http://{args.host}:{eff_port}")
            if getattr(args, "model", None):
                print(f"  Model:   would load '{args.model}'")
            return
        if getattr(args, "parallel", None) is not None and tcfg["engine"] == "radiance":
            set_radiance_parallel(args.host, eff_port, args.parallel)
            print(f"'{name}' is already running; updated live max-in-flight to {args.parallel}.")
        else:
            print(f"'{name}' ({target}) is already running on http://{args.host}:{eff_port}.")
        _load_optional_model(args, target, eff_port)
        return

    if check_missing and not dry_run and cfg is not None:
        res = handle_missing_models_for_target(target, cfg, args)
        if res.action == "exit_clean":
            return
        if res.action == "switch_target" and res.target:
            _use_target(args, res.target, check_missing=False)
            return

    if not info or getattr(args, "replace", False):
        _do_create(args, target, check_missing=False)
        return

    if dry_run:
        cmd = [get_runtime(), "start", name]
        print(f"[dry-run] start existing container '{name}' ({target})")
        print(f"  Config:  {gen_path}")
        print(f"  Command: {shlex.join(cmd)}")
        if getattr(args, "model", None):
            print(f"  Model:   would load '{args.model}' after /health passes")
        return

    # Container exists but is stopped: stop any other running engine (idle-gated), then start.
    stop_other_running_targets(target, args.host, args.port, force=getattr(args, "force", False))
    eff_port = (host_ports_from_info(info) or [args.port])[0]
    wait_for_port_free(args.host, eff_port)
    _activate_cpu_perf(cfg)
    lifecycle_start(name, runtime=get_runtime(), runner=run_cmd)
    _wait_healthy_or_die(name, args.host, eff_port, timeout=_health_timeout_for(target, args))
    print(f"Started '{name}' ({target}) on http://{args.host}:{eff_port}")
    _load_optional_model(args, target, eff_port)


def cmd_use(args: argparse.Namespace) -> None:
    """One-command engine switcher: stop other engines if idle, start (or create) target."""
    if not getattr(args, "dry_run", False):
        _ensure_first_run_memory_setup(args)
    target = resolve_target(args.target)
    _use_target(args, target, check_missing=True)


def cmd_start(args: argparse.Namespace) -> None:
    """Start target container (stopping other engines if idle; auto-creating if missing when --create)."""
    dry_run = bool(getattr(args, "dry_run", False))
    if not dry_run:
        _ensure_first_run_memory_setup(args)
    target = resolve_target(args.target)
    name = TARGETS[target]["container"]
    info = container_info(name)
    if not info:
        if getattr(args, "auto_create", True):
            _do_create(args, target, check_missing=True)
            return
        die(f"container '{name}' does not exist; run `llama-handler create {target}` or `use {target}` first")

    cfg, gen_path = _prepare_target_config(target, args)
    if dry_run:
        cmd = [get_runtime(), "start", name]
        print(f"[dry-run] start '{name}' ({target})")
        print(f"  Config:  {gen_path}")
        print(f"  Command: {shlex.join(cmd)}")
        if getattr(args, "model", None):
            print(f"  Model:   would load '{args.model}' after /health passes")
        return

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
    _activate_cpu_perf(cfg)
    lifecycle_start(name, runtime=get_runtime(), runner=run_cmd)
    _wait_healthy_or_die(name, args.host, eff_port, timeout=_health_timeout_for(target, args))
    print(f"Started '{name}' ({target}) on http://{args.host}:{eff_port}")
    _load_optional_model(args, target, eff_port)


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
    lifecycle_stop(name, runtime=get_runtime(), runner=run_cmd)
    print(f"Stopped '{name}'")
    _restore_cpu_perf_if_idle()


def cmd_restart(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    tcfg = TARGETS[target]
    name = tcfg["container"]
    info = container_info(name)
    if not info:
        die(f"container '{name}' does not exist; run `llama-handler create {target}` first")
    cfg, gen_path = _prepare_target_config(target, args, warn_missing=True)
    if getattr(args, "dry_run", False):
        cmd = [get_runtime(), "restart", name]
        print(f"[dry-run] restart '{name}' ({target})")
        print(f"  Config:  {gen_path}")
        print(f"  Command: {shlex.join(cmd)}")
        if getattr(args, "model", None):
            print(f"  Model:   would load '{args.model}' after /health passes")
        return
    if info.get("State", {}).get("Running") and not getattr(args, "force", False):
        eff_port = (host_ports_from_info(info) or [args.port])[0]
        busy = check_engine_busy(args.host, eff_port, tcfg["engine"])
        if busy.busy:
            detail_str = "; ".join(busy.details) if busy.details else f"{busy.in_flight} active request(s)"
            print(f"Warning: '{name}' is currently BUSY ({detail_str}).", file=sys.stderr)
            die(f"refusing to restart busy container '{name}' (pass --force to restart anyway)")
    _activate_cpu_perf(cfg)
    lifecycle_restart(name, runtime=get_runtime(), runner=run_cmd)
    eff_port = (host_ports_from_info(info) or [args.port])[0]
    _wait_healthy_or_die(name, args.host, eff_port, timeout=_health_timeout_for(target, args))
    print(f"Restarted '{name}' ({target}) on http://{args.host}:{eff_port}")
    _load_optional_model(args, target, eff_port)


def cmd_remove(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    name = TARGETS[target]["container"]
    if not container_exists(name):
        die(f"container '{name}' does not exist")
    lifecycle_remove(name, runtime=get_runtime(), runner=run_cmd)
    print(f"Removed '{name}'")
    _restore_cpu_perf_if_idle()


def cmd_logs(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    name = TARGETS[target]["container"]
    if not container_exists(name):
        die(f"container '{name}' does not exist")
    cmd = container_log_command(name, runtime=get_runtime(), follow=args.follow, tail=args.tail)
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


def _same_image_ref(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    na = a[len("docker.io/") :] if a.startswith("docker.io/") else a
    nb = b[len("docker.io/") :] if b.startswith("docker.io/") else b
    return na == nb


def cmd_update(args: argparse.Namespace) -> None:
    target = resolve_target(args.target)
    tcfg = TARGETS[target]
    name = tcfg["container"]
    cfg = _maybe_load_config(args, required=(tcfg["engine"] == "radiance"))
    image_override = getattr(args, "image", None)
    image = image_override or (get_radiance_image(cfg) if tcfg["engine"] == "radiance" else tcfg["image"])

    rt = get_runtime()
    info = container_info(name)
    existed = info is not None
    was_running = bool(info and info.get("State", {}).get("Running"))
    prev_image_name = image_name_from_info(info, image) if info else None
    prev_container_img_id = str(info["Image"]) if (info and info.get("Image")) else None

    if getattr(args, "start_after", False):
        should_start = True
    elif getattr(args, "no_start", False):
        should_start = False
    else:
        should_start = was_running

    # Idle-check the target container itself before pulling/removing when it is currently running.
    if was_running and not getattr(args, "force", False):
        eff_port = (host_ports_from_info(info) if info else []) or [args.port]
        busy = check_engine_busy(args.host, eff_port[0], tcfg["engine"])
        if busy.busy:
            detail_str = "; ".join(busy.details) if busy.details else f"{busy.in_flight} active request(s)"
            print(f"Warning: '{name}' is currently BUSY ({detail_str}).", file=sys.stderr)
            die(f"refusing to update busy container '{name}' (pass --force to update anyway)")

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

    if existed and (not saved_cmd or args.reset_args):
        _prepare_target_config(target, args, force_render=True, warn_missing=True)

    if getattr(args, "dry_run", False):
        print(f"[dry-run] update '{name}' ({target})")
        print(f"  Pull:    {shlex.join([rt, 'pull', image])} (+ latest matching version tag if floating)")
        if not existed:
            if should_start:
                _do_create(args, target, check_missing=False, start=True, image_override=image)
            else:
                print(f"  State:   container '{name}' does not exist; would only pull image")
            return
        if saved_cmd and not args.reset_args:
            replayed_cmd = rewrite_create_command(
                saved_cmd,
                start=should_start,
                old_image=prev_image_name,
                new_image=image,
            )
            print(f"  Command: {shlex.join(replayed_cmd)}")
        else:
            _do_create(args, target, check_missing=False, start=should_start, image_override=image)
        return

    pull_res = pull_image_with_version_tag(rt, image)
    ver_note = f" (version tag: {pull_res.version_tag})" if pull_res.version_tag else ""
    if pull_res.after_id:
        if pull_res.before_id and pull_res.before_id != pull_res.after_id:
            print(
                f"Image updated: {short_image_id(pull_res.before_id)} -> "
                f"{short_image_id(pull_res.after_id)}{ver_note}"
            )
        else:
            print(f"Image digest: {short_image_id(pull_res.after_id)}{ver_note}")
    elif ver_note:
        print(f"Resolved image version{ver_note}")

    # Prior state: container did not exist.
    if not existed:
        if not should_start:
            print(
                f"Pulled image for '{target}' ({image}{ver_note}). "
                f"Container '{name}' does not exist; not created (pass --start to create and start)."
            )
            return
        args.replace = False
        _do_create(args, target, check_missing=True, start=True, image_override=image)
        return

    # Skip unnecessary recreation when container already uses the exact pulled digest & desired state.
    if (
        prev_container_img_id
        and pull_res.after_id
        and prev_container_img_id == pull_res.after_id
        and _same_image_ref(prev_image_name, image)
        and not args.reset_args
        and not getattr(args, "force", False)
        and should_start == was_running
    ):
        state_lbl = "running" if was_running else "stopped"
        print(
            f"Container '{name}' ({target}) is already up to date "
            f"({short_image_id(pull_res.after_id)}{ver_note}); kept {state_lbl}."
        )
        return

    if should_start:
        stop_other_running_targets(target, args.host, args.port, force=getattr(args, "force", False))

    if was_running:
        print(f"Stopping running container '{name}'...")
        lifecycle_stop(name, runtime=rt, runner=run_cmd)

    print(f"Removing old container '{name}'...")
    lifecycle_remove(name, runtime=rt, runner=run_cmd)

    if saved_cmd and not args.reset_args:
        replayed_cmd = rewrite_create_command(
            saved_cmd,
            start=should_start,
            old_image=prev_image_name,
            new_image=image,
        )
        if should_start:
            print(f"Recreating and starting '{name}' with previous arguments...")
            prev_port = (host_ports_from_info(info) if info else []) or [args.port]
            wait_for_port_free(args.host, prev_port[0])
            _activate_cpu_perf(cfg)
            lifecycle_create(
                replayed_cmd,
                runtime=rt,
                name=name,
                image=image,
                restart=None,
                start=should_start,
                runner=run_cmd,
            )
            new_info = container_info(name)
            eff_port = (host_ports_from_info(new_info) if new_info else []) or [args.port]
            _wait_healthy_or_die(name, args.host, eff_port[0], timeout=_health_timeout_for(target, args))
            print(f"Updated and started '{name}' ({target})")
        else:
            print(f"Recreating '{name}' in stopped state with previous arguments...")
            lifecycle_create(
                replayed_cmd,
                runtime=rt,
                name=name,
                image=image,
                restart=None,
                start=should_start,
                runner=run_cmd,
            )
            _restore_cpu_perf_if_idle()
            reason = " (--no-start)" if getattr(args, "no_start", False) else " (preserved prior state)"
            print(
                f"Updated '{name}' ({target}) in stopped state{reason}; "
                f"run `llama-handler start {target}` to start."
            )
        return

    args.replace = False
    _do_create(args, target, check_missing=should_start, start=should_start, image_override=image)
    if not should_start:
        _restore_cpu_perf_if_idle()
