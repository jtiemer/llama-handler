"""CLI argparse tree construction, grouped help, typo suggestions, and entrypoint."""

from __future__ import annotations

import argparse
import contextlib
import difflib
import os
import re
import sys
from typing import Any, NoReturn

from llama_handler.cli.config_cmd import cmd_config
from llama_handler.cli.containers import (
    cmd_create,
    cmd_logs,
    cmd_remove,
    cmd_restart,
    cmd_start,
    cmd_stop,
    cmd_update,
    cmd_use,
)
from llama_handler.cli.hardware_cmd import (
    cmd_capabilities,
    cmd_hardware,
    cmd_help,
    cmd_open,
    cmd_status,
    cmd_version,
)
from llama_handler.cli.metrics_cmd import cmd_metrics
from llama_handler.cli.models import cmd_load, cmd_models, cmd_parallel, cmd_reload, cmd_unload
from llama_handler.common import (
    ALL_TARGET_CHOICES,
    DEFAULT_CONFIG_PATH,
    DEFAULT_HF_CACHE,
    DEFAULT_HOST,
    DEFAULT_METRICS_DIR,
    DEFAULT_PORT,
    DEFAULT_PRESET_REL,
    DEFAULT_RUNTIME,
)
from llama_handler.completion import cmd_completion
from llama_handler.container import set_runtime_override
from llama_handler.hardware import PROFILES
from llama_handler.reverse_proxy import DEFAULT_HTTPS_PORT, DEFAULT_PROXY_NETWORK, cmd_reverse_proxy
from llama_handler.version import format_version

_INVALID_CHOICE_RE = re.compile(
    r"argument (?P<arg>.+?): invalid choice: '(?P<bad>[^']+)'"
    r"(?:, maybe you meant [^?]+\?)? \(choose from (?P<choices>[^)]+)\)"
)

_TOP_LEVEL_USAGE = """
  llama-handler <action> [engine] [model] [options]
  lha           <action> [engine] [model] [options]

Examples:
  lha use     llama-rocm qwen4-35b-a3b-gguf --gpu 0
  lha start   radiance   --parallel 4
  lha restart llama-rocm
  lha load    qwen4-35b-a3b-iq4r
  lha stop    radiance
  lha status"""

_GROUPED_COMMANDS_EPILOG = """\
Commands by role:
  Engine lifecycle:
    use (switch)    Switch to an engine (stops idle sibling, creates/starts target, optional [model])
    create          Create and start an engine container (optional [model])
    start           Start an engine container (auto-creates unless --no-create, optional [model])
    stop            Stop a running container (refuses if busy unless --force)
    restart         Restart an existing container (optional [model])
    update          Pull latest image (+ version tag) preserving prior container state
    remove (rm)     Remove an existing container
    logs            Show or follow container logs
    open (ui)       Open active engine's Web UI on an isolated loopback origin

  Model control:
    models (ls)     List live models, --scan HF cache, or `models add <owner/repo>`
    load            Load a model by number or ID (offers hf download if missing)
    unload          Unload (or --park on Radiance) a model
    reload          Re-render & reload config on live server, or cycle a model
    parallel        Adjust client parallelism live (Radiance) or re-render presets.ini

  Inspection & telemetry:
    status          Containers, live server state, active models, and background downloads
    hardware (hw)   Show detected AMD GPU profile and local devices
    capabilities    List all CLI targets, commands, flags, and environment variables
    metrics         Aggregate container logs into Apache Parquet performance metrics
    version         Show version and git commit provenance (same as --version)

  Config & shell:
    config          Manage master models-config.yaml (init, memory, render, import-webui, scan, show)
    reverse-proxy   Manage bundled Caddy TLS reverse proxy (init, start, stop, status, export-ca, verify)
    completion      Print or install Bash/Zsh/Fish tab-completion and collision-safe `lha` alias
    help            Show top-level help or detailed help for any command (`help <action>`)

Run `llama-handler help <action>` or `llama-handler <action> --help` for full options of any command."""


class SmartArgumentParser(argparse.ArgumentParser):
    """ArgumentParser with clean, human-readable errors and 'Did you mean ...?' suggestions."""

    def error(self, message: str) -> NoReturn:
        m = _INVALID_CHOICE_RE.search(message)
        if m:
            arg = m.group("arg").strip()
            bad = m.group("bad")
            choices = [c.strip().strip("'\"") for c in m.group("choices").split(",") if c.strip()]
            matches = difflib.get_close_matches(bad, choices, n=3, cutoff=0.5)

            if arg == "<action>":
                lines = [f"error: unknown command '{bad}'"]
                if matches:
                    lines.append(f"  Did you mean: {', '.join(matches)}?")
                lines.append("  Run `llama-handler help` to see available commands.")
                self.exit(2, "\n".join(lines) + "\n")

            if arg == "config_action":
                arg_label = "config subcommand"
            elif arg == "reverse_proxy_action":
                arg_label = "reverse-proxy subcommand"
            elif arg == "completion_action":
                arg_label = "completion subcommand"
            elif arg == "target" and "radiance" in choices:
                arg_label = "engine"
            else:
                arg_label = arg

            lines = [f"error: invalid value '{bad}' for {arg_label}"]
            if matches:
                lines.append(f"  Did you mean: {', '.join(matches)}?")
            if len(choices) <= 10:
                lines.append(f"  Valid values: {', '.join(choices)}")
            help_cmd = "llama-handler help" if self.prog == "llama-handler" else f"{self.prog} --help"
            lines.append(f"  Run `{help_cmd}` for usage.")
            self.exit(2, "\n".join(lines) + "\n")

        help_cmd = "llama-handler help" if self.prog == "llama-handler" else f"{self.prog} --help"
        self.exit(2, f"error: {message}\n  Run `{help_cmd}` for usage.\n")


def _common_parser(suppress_defaults: bool = False) -> SmartArgumentParser:
    p = SmartArgumentParser(add_help=False)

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
        help=(
            "Client parallelism (llama `parallel` / Radiance `max-num-seqs`; "
            f"default from hardware profile){suffix}"
        ),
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
        help=(
            "llama.cpp --models-memory-margin in MiB "
            f"(default: hardware.min_vram_free_mib on discrete GPUs; 0 to disable){suffix}"
        ),
    )
    p.add_argument(
        "--max-ram-gb",
        type=float,
        default=None,
        help=f"Override container RAM limit in GiB (0 = unlimited; default from models-config.yaml){suffix}",
    )
    p.add_argument("--lan", action="store_true", help=f"Bind 0.0.0.0 instead of 127.0.0.1{suffix}")
    p.add_argument(
        "--network",
        default=None,
        help=(
            "Attach container to a user-defined container network (e.g. llama-paddock for Caddy TLS proxy; "
            f"use 'default' to ignore models-config.yaml network){suffix}"
        ),
    )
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
    p.add_argument(
        "--gpu",
        "--device",
        dest="gpu",
        default=None,
        help="Compute device selector across all engines: GPU index (e.g. 0), `apu`, `cpu`, or `auto`",
    )
    p.add_argument(
        "--seccomp",
        default=None,
        help="Radiance seccomp profile: unconfined, bundled, or absolute JSON path",
    )
    p.add_argument(
        "--no-webui",
        action="store_true",
        help=f"Disable llama.cpp's built-in Web UI (--no-webui){suffix}",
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
    p.add_argument(
        "--download-missing",
        action="store_true",
        help="Start background hf downloads for missing models without prompting",
    )
    p.add_argument(
        "--no-download",
        action="store_true",
        help="Do not prompt to download missing models via hf CLI",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved podman/docker command and config path without executing",
    )


def build_parser() -> argparse.ArgumentParser:
    common = _common_parser(suppress_defaults=True)
    parser = SmartArgumentParser(
        prog="llama-handler",
        usage=_TOP_LEVEL_USAGE,
        description="Manage llama.cpp (ROCm/Vulkan) and Radiance containers and live model fleets.",
        epilog=_GROUPED_COMMANDS_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        parents=[_common_parser()],
    )
    parser.add_argument("--version", action="version", version=format_version())

    sub = parser.add_subparsers(dest="command", required=True, metavar="<action>", help=argparse.SUPPRESS)

    p_cap = sub.add_parser(
        "capabilities", aliases=["caps", "help-all"], parents=[common], help="List all CLI capabilities"
    )
    p_cap.add_argument("target", nargs="?", help="Show full help for one command instead of the overview")
    p_cap.add_argument("--json", action="store_true", help="Print capabilities overview as JSON")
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
    p_stat.add_argument("--json", action="store_true", help="Print container and server status as JSON")
    p_stat.set_defaults(func=cmd_status)

    p_open = sub.add_parser(
        "open",
        aliases=["ui"],
        parents=[common],
        help="Open active engine's Web UI using an isolated loopback origin (avoids SW/cache hijack)",
    )
    p_open.add_argument(
        "--print",
        dest="print_only",
        action="store_true",
        help="Print the isolated Web UI URL without launching a browser",
    )
    p_open.set_defaults(func=cmd_open)

    p_use = sub.add_parser(
        "use",
        aliases=["switch"],
        parents=[common],
        help=(
            "Switch to llama-rocm, llama-vulkan, or radiance (stops other engine if idle, creates if needed)"
        ),
    )
    p_use.add_argument(
        "target",
        choices=ALL_TARGET_CHOICES,
        help="Target engine (llama-rocm, llama-vulkan, radiance; aliases: rocm, vulkan)",
    )
    p_use.add_argument("model", nargs="?", default=None, help="Optional model key or ID to load after start")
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
        "model", nargs="?", default=None, help="Optional model key or ID to load after start"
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
        "model", nargs="?", default=None, help="Optional model key or ID to load after start"
    )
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
    p_restart.add_argument(
        "model", nargs="?", default=None, help="Optional model key or ID to load after restart"
    )
    p_restart.add_argument("--force", action="store_true", help="Restart even if requests are in flight")
    p_restart.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved restart command and config path without executing",
    )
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
        help=(
            "Write a full dump from earliest logs to now "
            "(`inference_metrics_full_<UTC>.parquet`, excluded from incremental watermarks)"
        ),
    )
    p_metrics.add_argument("--json", action="store_true", help="Print collection summary as JSON")
    p_metrics.set_defaults(func=cmd_metrics)

    p_upd = sub.add_parser(
        "update",
        parents=[common],
        help="Pull latest image (+ version tag) and update container preserving its prior state",
    )
    p_upd.add_argument("target", choices=ALL_TARGET_CHOICES, help="Target engine")
    p_upd.add_argument(
        "--image",
        default=None,
        help="Override target container image/tag to pull and use",
    )
    upd_start_grp = p_upd.add_mutually_exclusive_group()
    upd_start_grp.add_argument(
        "--start",
        dest="start_after",
        action="store_true",
        help="Start (or create and start) container after updating, even if previously stopped/not created",
    )
    upd_start_grp.add_argument(
        "--no-start",
        dest="no_start",
        action="store_true",
        help="Leave container stopped after updating, even if previously running",
    )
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
    p_load.add_argument(
        "--download-missing",
        action="store_true",
        help="Start background hf download without prompting if the model is not cached",
    )
    p_load.add_argument(
        "--no-download",
        action="store_true",
        help="Do not prompt to download if the model is not cached",
    )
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
        "config",
        parents=[common],
        help="Manage master models-config.yaml (init, memory, render, import-webui, scan, show)",
    )
    p_cfg.set_defaults(func=cmd_config)
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=False)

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
        "--network",
        default=None,
        help="Target container network (bridge network renders Radiance server.host as 0.0.0.0)",
    )
    p_cfg_render.add_argument(
        "--force", action="store_true", help="Overwrite even if target is newer than master YAML"
    )
    p_cfg_render.add_argument(
        "--download-missing",
        action="store_true",
        help="Start background hf downloads for configured models missing from HF cache",
    )
    p_cfg_render.set_defaults(func=cmd_config)

    p_cfg_import_webui = cfg_sub.add_parser(
        "import-webui",
        parents=[common],
        help="Import an exported llama.cpp Web UI JSON file into llama.webui in models-config.yaml",
    )
    p_cfg_import_webui.add_argument("json_file", help="Path to exported llama.cpp Web UI settings JSON")
    p_cfg_import_webui.set_defaults(func=cmd_config)

    p_cfg_scan = cfg_sub.add_parser(
        "scan", parents=[common], help="Scan HF cache and show discovered models and compatible engines"
    )
    p_cfg_scan.add_argument("--json", action="store_true", help="Print scan results as JSON")
    p_cfg_scan.set_defaults(func=cmd_config)

    p_cfg_show = cfg_sub.add_parser(
        "show", parents=[common], help="Show resolved master config paths, hardware profile, and models"
    )
    p_cfg_show.add_argument("--json", action="store_true", help="Print resolved config summary as JSON")
    p_cfg_show.set_defaults(func=cmd_config)

    p_rp = sub.add_parser(
        "reverse-proxy",
        parents=[common],
        help="Manage bundled Caddy TLS reverse proxy (init, start, stop, status, export-ca, verify)",
    )
    p_rp.set_defaults(func=cmd_reverse_proxy)
    rp_sub = p_rp.add_subparsers(dest="reverse_proxy_action", required=False)

    p_rp_init = rp_sub.add_parser(
        "init",
        parents=[common],
        help="Create network, Caddyfile, 0600 proxy.env, client helper, and Podman Quadlet",
    )
    p_rp_init.add_argument(
        "--remote-host",
        default=None,
        help="Remote hostname for HTTPS (e.g. host.fritz.box)",
    )
    p_rp_init.add_argument(
        "--https-port",
        type=int,
        default=DEFAULT_HTTPS_PORT,
        help=f"HTTPS port published by Caddy (default: {DEFAULT_HTTPS_PORT})",
    )
    p_rp_init.add_argument(
        "--tls-mode",
        default="internal",
        help="TLS mode: 'internal' (Caddy local CA) or ACME email/directive (default: internal)",
    )
    p_rp_init.add_argument(
        "--network",
        default=DEFAULT_PROXY_NETWORK,
        help=f"Shared container network name (default: {DEFAULT_PROXY_NETWORK})",
    )
    p_rp_init.add_argument("--force", action="store_true", help="Overwrite existing reverse-proxy files")
    p_rp_init.add_argument("--no-quadlet", action="store_true", help="Skip installing Podman Quadlet unit")
    p_rp_init.set_defaults(func=cmd_reverse_proxy)

    p_rp_start = rp_sub.add_parser("start", parents=[common], help="Start Caddy reverse proxy")
    p_rp_start.add_argument(
        "--network",
        default=DEFAULT_PROXY_NETWORK,
        help=f"Shared container network name (default: {DEFAULT_PROXY_NETWORK})",
    )
    p_rp_start.set_defaults(func=cmd_reverse_proxy)

    p_rp_stop = rp_sub.add_parser("stop", parents=[common], help="Stop Caddy reverse proxy")
    p_rp_stop.set_defaults(func=cmd_reverse_proxy)

    p_rp_restart = rp_sub.add_parser("restart", parents=[common], help="Restart Caddy reverse proxy")
    p_rp_restart.add_argument(
        "--network",
        default=DEFAULT_PROXY_NETWORK,
        help=f"Shared container network name (default: {DEFAULT_PROXY_NETWORK})",
    )
    p_rp_restart.set_defaults(func=cmd_reverse_proxy)

    p_rp_status = rp_sub.add_parser("status", parents=[common], help="Show Caddy reverse-proxy status")
    p_rp_status.add_argument("--json", action="store_true", help="Print status as JSON")
    p_rp_status.set_defaults(func=cmd_reverse_proxy)

    p_rp_ca = rp_sub.add_parser(
        "export-ca",
        parents=[common],
        help="Export public Caddy root CA (never private key) and combined user CA bundle",
    )
    p_rp_ca.add_argument("--out", default=None, help="Output directory for caddy-root.crt & ca-bundle.crt")
    p_rp_ca.set_defaults(func=cmd_reverse_proxy)

    p_rp_val = rp_sub.add_parser("validate", parents=[common], help="Validate Caddyfile syntax via Caddy")
    p_rp_val.add_argument("--caddyfile", default=None, help="Path to Caddyfile (default: bundled template)")
    p_rp_val.set_defaults(func=cmd_reverse_proxy)

    p_rp_ver = rp_sub.add_parser(
        "verify",
        parents=[common],
        help="Run strict CA-verified TLS, routing, auth, admin-403, and fail-fast 503 checks",
    )
    p_rp_ver.add_argument(
        "--env-file",
        default=None,
        help="Path to proxy.env (default: ~/.config/llama-handler/proxy.env)",
    )
    p_rp_ver.add_argument(
        "--cacert",
        default=None,
        help="Path to public CA certificate (default: exported caddy-root.crt)",
    )
    p_rp_ver.add_argument(
        "--test-recovery",
        choices=["radiance", "llama-rocm", "llama-vulkan"],
        default=None,
        help="Optionally stop & restart a backend container to assert 503 -> 200 recovery",
    )
    p_rp_ver.add_argument("--json", action="store_true", help="Print verification report as JSON")
    p_rp_ver.set_defaults(func=cmd_reverse_proxy)

    p_comp = sub.add_parser(
        "completion",
        parents=[common],
        help="Print or install Bash/Zsh/Fish tab-completion and collision-safe `lha` alias",
    )
    p_comp.add_argument(
        "completion_action",
        nargs="?",
        default=None,
        choices=["bash", "zsh", "fish", "install"],
        help="Print script (`bash`, `zsh`, `fish`) or install user-local completion (`install`)",
    )
    p_comp.add_argument(
        "--shell",
        choices=["auto", "bash", "zsh", "fish"],
        default="auto",
        help="Target shell for `completion install` (default: auto-detect from $SHELL)",
    )
    p_comp.add_argument(
        "--rc",
        action="store_true",
        help="Idempotently add the startup source/alias block to ~/.bashrc or ~/.zshrc on `install`",
    )
    p_comp.set_defaults(func=cmd_completion)

    p_help = sub.add_parser(
        "help",
        parents=[common],
        help="Show top-level help or detailed help for any command (`help <action>`)",
    )
    p_help.add_argument(
        "target",
        nargs="*",
        help="Optional command (and subcommand) to show help for (e.g. `help use` or `help config render`)",
    )
    p_help.set_defaults(func=cmd_help)

    p_ver = sub.add_parser(
        "version",
        parents=[common],
        help="Show version and git commit provenance (same as `--version`)",
    )
    p_ver.add_argument("--json", action="store_true", help="Print version provenance as JSON")
    p_ver.set_defaults(func=cmd_version)

    return parser


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Ultra-fast completion path: bypass full argparse/engine imports when invoked as `_complete`.
    if raw_argv and raw_argv[0] == "_complete":
        from llama_handler.completion import run_fast_complete

        raise SystemExit(run_fast_complete(raw_argv[1:]))

    parser = build_parser()
    if not raw_argv:
        print(parser.format_help(), end="")
        return
    args = parser.parse_args(raw_argv)
    set_runtime_override(getattr(args, "runtime", None))
    try:
        args.func(args)
    except BrokenPipeError:
        # Clean exit when output is piped to `head`, `less`, etc.
        with contextlib.suppress(OSError):
            sys.stdout.close()
        os._exit(0)
