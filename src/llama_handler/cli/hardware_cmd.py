"""CLI handlers for `capabilities`, `hardware`, and `status`."""

from __future__ import annotations

import argparse
import difflib
import json
import webbrowser
from pathlib import Path
from typing import Any

from llama_handler.cli.helpers import _maybe_load_config
from llama_handler.cli.style import bold, status_badge
from llama_handler.common import ENV_VARS, TARGETS, die
from llama_handler.container import (
    container_info,
    get_runtime,
    host_ports_from_info,
    image_name_from_info,
    preflight_port_and_engine,
)
from llama_handler.cpu_power import read_saved_cpu_power_state
from llama_handler.engines import (
    check_engine_busy,
    engine_webui_url,
    fetch_models_raw,
    normalize_models,
)
from llama_handler.hardware import cpu_info_as_dict, detect_cpu_info, detect_hardware, profile_as_dict
from llama_handler.hf import list_active_downloads
from llama_handler.http_client import api_url
from llama_handler.version import format_version, get_version_info


def _lookup_subparser(parser: argparse.ArgumentParser, name: str) -> argparse.ArgumentParser:
    sub_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    subparser = sub_action._name_parser_map.get(name)
    if subparser is None:
        valid = sorted(k for k in sub_action._name_parser_map if not k.startswith("_"))
        matches = difflib.get_close_matches(name, valid, n=3, cutoff=0.5)
        hint = f" Did you mean: {', '.join(matches)}?" if matches else ""
        die(f"unknown command '{name}'.{hint} Run `llama-handler help` for the command list.")
    return subparser


def cmd_help(args: argparse.Namespace) -> None:
    """Print top-level grouped help, or detailed help for a specific command/subcommand."""
    from llama_handler.cli.main import build_parser

    parser = build_parser()
    targets: list[str] = list(getattr(args, "target", None) or [])
    if not targets:
        print(parser.format_help(), end="")
        return

    cur = _lookup_subparser(parser, targets[0])
    for nested in targets[1:]:
        sub_actions = [a for a in cur._actions if isinstance(a, argparse._SubParsersAction)]
        if not sub_actions:
            die(f"command '{targets[0]}' has no subcommand '{nested}'")
        cur = _lookup_subparser(cur, nested)
    print(cur.format_help(), end="")


def cmd_version(args: argparse.Namespace) -> None:
    """Print version and git commit provenance (plain text or `--json`)."""
    info = get_version_info()
    if getattr(args, "json", False):
        print(json.dumps({"formatted": format_version(info), **info.as_dict()}, indent=2))
        return
    print(format_version(info))


def cmd_capabilities(args: argparse.Namespace) -> None:
    """Generate the overview directly from the argparse tree so it cannot drift."""
    from llama_handler.cli.main import build_parser

    parser = build_parser()
    sub_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    if args.target:
        subparser = _lookup_subparser(parser, args.target)
        print(subparser.format_help(), end="")
        return

    help_by_dest = {a.dest: a.help for a in sub_action._choices_actions}
    commands_list: list[dict[str, Any]] = []
    printed: set[int] = set()
    for name, sub in sub_action._name_parser_map.items():
        if id(sub) in printed or name.startswith("_"):
            continue
        printed.add(id(sub))
        aliases = [n for n, s in sub_action._name_parser_map.items() if s is sub and n != name]
        commands_list.append({"name": name, "aliases": aliases, "help": help_by_dest.get(name) or ""})

    global_opts: list[dict[str, Any]] = []
    for action in parser._actions:
        if not action.option_strings or isinstance(action, argparse._SubParsersAction):
            continue
        if action.dest in {"help", "version"}:
            continue
        global_opts.append({"flags": list(action.option_strings), "help": action.help or ""})

    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "version": get_version_info().as_dict(),
                    "targets": sorted(TARGETS.keys()),
                    "commands": commands_list,
                    "global_options": global_opts,
                    "env_vars": [{"name": n, "default": d, "description": desc} for n, d, desc in ENV_VARS],
                },
                indent=2,
            )
        )
        return

    print(f"{format_version()} capabilities:")
    print()
    print(bold("Targets (containers / engines):"))
    print("  llama-rocm (alias: rocm)         llama.cpp server on ROCm (/dev/kfd + /dev/dri)")
    print("  llama-vulkan (alias: vulkan)     llama.cpp server on Vulkan (/dev/dri)")
    print("  radiance                         Radiance multi-model fleet on ROCm (/dev/kfd + /dev/dri)")
    print()
    print(bold("Commands:"))
    for c in commands_list:
        aliases = c["aliases"]
        label = c["name"] + (f" ({', '.join(aliases)})" if aliases else "")
        print(f"  {label:<32} {c['help']}")
    print()
    print(bold("Global options (usable before or after the subcommand):"))
    for opt in global_opts:
        print(f"  {'/'.join(opt['flags']):<32} {opt['help']}")
    print()
    print(bold("Environment variables (defaults for matching global options):"))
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

    cpu = detect_cpu_info()
    saved_cpu_power = read_saved_cpu_power_state()

    if args.json:
        payload = profile_as_dict(hw)
        payload["cpu"] = cpu_info_as_dict(cpu)
        payload["cpu_power_managed"] = saved_cpu_power
        print(json.dumps(payload, indent=2))
        return

    print(f"Hardware profile: {hw.name}")
    print(f"  Description:      {hw.label}")
    print(f"  GFX target:       {hw.gfx_target or 'unknown'}")
    print(f"  Unified memory:   {'yes (APU)' if hw.unified_memory else 'no (discrete VRAM)'}")
    if hw.vram_mib is not None:
        print(f"  VRAM detected:    {hw.vram_mib} MiB ({hw.vram_mib / 1024:.1f} GiB)")
    if hw.ram_mib is not None:
        print(f"  System RAM:       {hw.ram_mib} MiB ({hw.ram_mib / 1024:.1f} GiB)")
    if cpu.governor or cpu.epp:
        cpu_scale = ", ".join(
            p
            for p in (f"governor={cpu.governor}" if cpu.governor else "", f"epp={cpu.epp}" if cpu.epp else "")
            if p
        )
        managed = (
            f"  [managed via {saved_cpu_power['backend']}; will restore '{saved_cpu_power['previous']}']"
            if saved_cpu_power and saved_cpu_power.get("previous")
            else ""
        )
        print(f"  CPU scaling:      {cpu_scale}{managed}")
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
    containers_data: list[dict[str, Any]] = []
    for target, cfg in TARGETS.items():
        name = cfg["container"]
        info = container_info(name)
        if not info:
            containers_data.append(
                {
                    "target": target,
                    "container": name,
                    "exists": False,
                    "state": "not created",
                    "image": cfg["image"],
                    "ports": [],
                }
            )
            continue
        state = info.get("State", {}).get("Status", "unknown")
        image = image_name_from_info(info, cfg["image"])
        ports = host_ports_from_info(info)
        containers_data.append(
            {
                "target": target,
                "container": name,
                "exists": True,
                "state": state,
                "image": image,
                "ports": ports,
            }
        )

    eff_port, engine = preflight_port_and_engine(args.host, args.port)
    server_data: dict[str, Any] = {
        "url": api_url(args.host, eff_port, ""),
        "reachable": engine is not None,
        "engine": engine,
    }
    models: list[Any] = []
    active: list[str] = []
    warm: list[Any] = []
    busy_report: Any = None
    if engine is not None:
        raw = fetch_models_raw(args.host, eff_port, engine)
        models = normalize_models(raw, engine)
        active = [m.id for m in models if m.status in {"loaded", "resident"}]
        warm = [m for m in models if m.status in {"sleeping", "parked"}]
        busy_report = check_engine_busy(args.host, eff_port, engine)
        server_data.update(
            {
                "webui_url": engine_webui_url(args.host, eff_port, engine),
                "models_available": len(models),
                "active_models": active,
                "warm_models": [{"id": m.id, "status": m.status} for m in warm],
                "busy": busy_report.busy,
                "in_flight": busy_report.in_flight,
                "waiting": busy_report.waiting,
            }
        )

    hf_cache = (
        Path(getattr(args, "hf_cache", "")).expanduser().resolve()
        if getattr(args, "hf_cache", None)
        else None
    )
    active_dls = list_active_downloads(hf_cache) if hf_cache is not None else []

    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "version": get_version_info().as_dict(),
                    "runtime": rt,
                    "containers": containers_data,
                    "server": server_data,
                    "downloads": [
                        {
                            "pid": j.pid,
                            "repo": j.repo,
                            "include": list(j.include),
                            "log_path": str(j.log_path),
                            "started_at": j.started_at,
                        }
                        for j in active_dls
                    ],
                },
                indent=2,
            )
        )
        return

    print(bold(f"Containers (runtime: {rt}):"))
    for row in containers_data:
        if not row["exists"]:
            print(
                f"  {row['target']:<13}  {row['container']:<13}  "
                f"{status_badge('not created')}  ({row['image']})"
            )
            continue
        port_note = f"  ports: {', '.join(map(str, row['ports']))}" if row["ports"] else ""
        st_padded = f"{row['state']:<11}"
        st_colored = st_padded.replace(row["state"], status_badge(row["state"]), 1)
        print(f"  {row['target']:<13}  {row['container']:<13}  {st_colored}  ({row['image']}){port_note}")

    server_url = server_data["url"]
    print(f"\n{bold(f'Server ({server_url}):')}")
    if engine is None:
        print(f"  {status_badge('unreachable')}")
    else:
        busy_str = (
            f", {status_badge('BUSY')} ({busy_report.in_flight} in-flight)"
            if busy_report.busy
            else f", {status_badge('idle')}"
        )
        warm_str = f", {len(warm)} sleeping/parked" if warm else ""
        print(
            f"  {status_badge('reachable')} [{engine}] ({len(models)} models available, "
            f"{len(active)} active{warm_str}{busy_str})"
        )
        print(f"  web UI:   {server_data['webui_url']}")
        for mid in active:
            print(f"  active:   {mid}")
        for m in warm:
            print(f"  {m.status:<8}: {m.id}")

    if active_dls:
        print(f"\n{bold(f'Background HF downloads ({len(active_dls)} active):')}")
        for job in active_dls:
            inc = f" include={','.join(job.include)}" if job.include else ""
            print(f"  PID {job.pid:<7}  {job.repo}{inc}  (log: {job.log_path})")


def cmd_open(args: argparse.Namespace) -> None:
    """Open (or print) the active engine's Web UI using an isolated loopback origin."""
    eff_port, engine = preflight_port_and_engine(args.host, args.port)
    if engine is None:
        die(
            f"cannot reach any llama.cpp or Radiance server at http://{args.host}:{args.port}. "
            "Run `llama-handler status` or `llama-handler use <llama-rocm|llama-vulkan|radiance>`."
        )
    url = engine_webui_url(args.host, eff_port, engine)
    print(f"Web UI ({engine}): {url}")
    if not getattr(args, "print_only", False):
        webbrowser.open(url)
