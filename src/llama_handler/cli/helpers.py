"""Shared CLI helpers for config loading, rendering, memory limits, and health timeouts."""

from __future__ import annotations

import argparse
import importlib.resources
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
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
    MissingModel,
    format_models_add_command,
    get_container_network,
    get_radiance_container_ram_mib,
    has_memory_reserves_configured,
    inspect_all_models,
    inspect_target_models,
    load_master_config,
    prompt_memory_reserves,
    render_llama_webui_json,
    render_presets_ini,
    render_radiance_yaml,
    save_memory_reserves_to_yaml,
)
from llama_handler.engines import ModelInfo, get_radiance_api_key
from llama_handler.hardware import MemoryReserves, detect_hardware
from llama_handler.hf import DownloadJob, find_active_download, start_managed_hf_download


@dataclass(frozen=True)
class MissingModelResolution:
    """Outcome of interactive/non-interactive missing-model handling."""

    action: str  # "proceed" | "switch_target" | "load_model" | "exit_clean"
    target: str | None = None
    model_id: str | None = None
    downloads_started: list[DownloadJob] = field(default_factory=list)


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
    warn_missing: bool = False,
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
        container_network = get_container_network(cfg, getattr(args, "network", None))
        rad_path, wrote = render_radiance_yaml(
            cfg,
            port=args.port,
            lan=getattr(args, "lan", False),
            api_key_env=api_key_env,
            container_network=container_network,
            force=force_render,
            parallel_forced=parallel_forced,
            warn_missing=warn_missing,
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
            warn_missing=warn_missing,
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


def _prompt_yes_no(prompt_text: str, *, reader: Callable[[str], str], default: bool = False) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        try:
            ans = reader(f"{prompt_text} {suffix}: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("", file=sys.stderr)
            return False
        if not ans:
            return default
        if ans in {"y", "yes"}:
            return True
        if ans in {"n", "no"}:
            return False
        print("  Please answer 'y' or 'n'.", file=sys.stderr)


def _prompt_choice(
    prompt_text: str,
    count: int,
    *,
    reader: Callable[[str], str],
) -> int | None:
    """Return a 1-based selection index or None if user declines/skips."""
    while True:
        try:
            ans = reader(f"{prompt_text} [1-{count}, or Enter/n to skip]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("", file=sys.stderr)
            return None
        if not ans or ans in {"n", "no", "0", "q", "skip"}:
            return None
        if ans.isdigit():
            idx = int(ans)
            if 1 <= idx <= count:
                return idx
        print(f"  Please enter a number between 1 and {count}, or press Enter to skip.", file=sys.stderr)


def start_downloads_for_missing(
    missing: list[MissingModel],
    cfg: MasterConfig,
    args: argparse.Namespace,
) -> list[DownloadJob]:
    """Kick off deduplicated managed background `hf` downloads for missing models."""
    api_key_env = DEFAULT_RADIANCE_API_KEY_ENV if get_radiance_api_key() else None
    seen: set[tuple[str, tuple[str, ...]]] = set()
    jobs: list[DownloadJob] = []

    for m in missing:
        if not m.repo_id:
            print(
                f"Note: cannot auto-download '{m.display_id}' (no HF repo ID; spec: {m.spec}).",
                file=sys.stderr,
            )
            continue
        key = (m.repo_id, tuple(sorted(m.include)))
        if key in seen:
            continue
        seen.add(key)

        try:
            job = start_managed_hf_download(
                m.repo_id,
                cfg.hf_cache,
                include=m.include,
                config_path=cfg.path,
                port=getattr(args, "port", None),
                lan=getattr(args, "lan", None),
                api_key_env=api_key_env,
                parallel=getattr(args, "parallel", None),
                hardware_profile=getattr(args, "hardware_profile", None),
                preset_file=getattr(args, "preset_file", None),
            )
        except SystemExit:
            # `start_managed_hf_download` already printed the diagnostic (e.g., missing `hf` or login);
            # stop trying further downloads so the caller can still offer cached alternatives.
            break

        jobs.append(job)
        if job.already_running:
            print(f"Background download already running for '{job.repo}' (PID {job.pid})")
        else:
            print(f"Started background Hugging Face download for '{job.repo}' (PID {job.pid})")
        print(f"  Cache:   {cfg.hf_cache / 'hub'}")
        print(f"  Log:     {job.log_path}")
        print(f"  Follow:  tail -f {job.log_path}")
    return jobs


def handle_missing_models_for_target(
    target: str,
    cfg: MasterConfig,
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] | None = None,
) -> MissingModelResolution:
    """Warn on missing models for `target`, offer background `hf` download and cached alternatives."""
    check = inspect_target_models(cfg, target)
    if not check.missing:
        return MissingModelResolution(action="proceed", target=target)

    reader = input_fn if input_fn is not None else input
    active_by_model: dict[MissingModel, DownloadJob | None] = {}
    for m in check.missing:
        active_by_model[m] = (
            find_active_download(cfg.hf_cache, m.repo_id, include=m.include) if m.repo_id else None
        )

    print(
        f"Warning: {len(check.missing)} configured model(s) for '{target}' are not available in "
        f"{cfg.hf_cache / 'hub'}:",
        file=sys.stderr,
    )
    for m in check.missing:
        job = active_by_model[m]
        dl_note = f" [downloading, PID {job.pid}]" if job is not None else ""
        print(f"  - {m.display_id} ({m.reason}){dl_note}", file=sys.stderr)

    downloadable = [m for m in check.missing if m.repo_id]
    to_start = [m for m in downloadable if active_by_model[m] is None]
    already_active = [j for j in active_by_model.values() if j is not None]

    flag_download = bool(getattr(args, "download_missing", False))
    flag_no_download = bool(getattr(args, "no_download", False))
    interactive = (
        (input_fn is not None or _is_interactive_tty()) and not flag_download and not flag_no_download
    )

    started_jobs: list[DownloadJob] = []
    if flag_download and to_start:
        started_jobs = start_downloads_for_missing(to_start, cfg, args)
    elif interactive and to_start:
        if _prompt_yes_no(
            f"Download missing model(s) in the background via hf CLI into {cfg.hf_cache / 'hub'}?",
            reader=reader,
            default=False,
        ):
            started_jobs = start_downloads_for_missing(to_start, cfg, args)
    elif not interactive and not flag_download:
        for m in to_start:
            print(f"  Download manually: {format_models_add_command(m)}", file=sys.stderr)

    any_download_active = bool(started_jobs or already_active)

    # Regardless of download answer, inspect alternative available (cached) models/engines.
    all_checks = inspect_all_models(cfg)
    alternatives: list[tuple[str, str]] = []
    if check.available:
        names = ", ".join(a.display_id for a in check.available)
        alternatives.append((f"Continue starting {target} with cached model(s): {names}", target))
    for alt_target in ("radiance", "llama-rocm", "llama-vulkan"):
        if alt_target == target:
            continue
        alt_check = all_checks[alt_target]
        if alt_check.available:
            names = ", ".join(a.display_id for a in alt_check.available)
            alternatives.append((f"Switch to {alt_target} (cached: {names})", alt_target))

    if interactive:
        if alternatives:
            print("\nAvailable cached alternatives:", file=sys.stderr)
            for idx, (label, _) in enumerate(alternatives, start=1):
                print(f"  {idx}. {label}", file=sys.stderr)
            choice = _prompt_choice(
                "Start an alternative available model/engine?",
                len(alternatives),
                reader=reader,
            )
            if choice is not None:
                chosen_target = alternatives[choice - 1][1]
                action = "proceed" if chosen_target == target else "switch_target"
                return MissingModelResolution(
                    action=action,
                    target=chosen_target,
                    downloads_started=started_jobs,
                )
        else:
            print(
                f"No alternative cached models or engines are currently available in {cfg.hf_cache / 'hub'}.",
                file=sys.stderr,
            )

        if any_download_active:
            print(
                "Background download(s) will continue; radiance.yaml / presets.ini will update "
                "automatically once complete."
            )
        else:
            print(f"Exiting without starting '{target}'.")
        return MissingModelResolution(action="exit_clean", downloads_started=started_jobs)

    # Non-interactive behavior: if cached models exist for target, proceed with them; else exit cleanly.
    if check.available:
        return MissingModelResolution(action="proceed", target=target, downloads_started=started_jobs)

    if any_download_active:
        print(
            "Background download(s) running; radiance.yaml / presets.ini will update "
            "automatically once complete."
        )
    else:
        print(
            f"No cached models available for '{target}' in {cfg.hf_cache / 'hub'}; "
            "exiting without starting container.",
            file=sys.stderr,
        )
    return MissingModelResolution(action="exit_clean", downloads_started=started_jobs)


def handle_missing_model_for_load(
    selector: str,
    live_engine: str,
    live_models: list[ModelInfo],
    cfg: MasterConfig,
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] | None = None,
) -> MissingModelResolution | None:
    """If `selector` matches a configured uncached model, run the missing-model prompt flow.

    Returns `None` if `selector` does not correspond to any configured missing model.
    """
    all_checks = inspect_all_models(cfg)
    engine_targets = ("radiance",) if live_engine == "radiance" else ("llama-rocm", "llama-vulkan")

    matched: MissingModel | None = None
    for t in (*engine_targets, "radiance", "llama-rocm", "llama-vulkan"):
        for m in all_checks[t].missing:
            if selector in {m.display_id, m.model_key, m.repo_id, m.spec}:
                matched = m
                break
        if matched is not None:
            break

    if matched is None:
        return None

    reader = input_fn if input_fn is not None else input
    active_job = (
        find_active_download(cfg.hf_cache, matched.repo_id, include=matched.include)
        if matched.repo_id
        else None
    )
    dl_note = f" [downloading, PID {active_job.pid}]" if active_job is not None else ""
    print(
        f"Warning: model '{matched.display_id}' is not available in {cfg.hf_cache / 'hub'} "
        f"({matched.reason}){dl_note}.",
        file=sys.stderr,
    )

    flag_download = bool(getattr(args, "download_missing", False))
    flag_no_download = bool(getattr(args, "no_download", False))
    interactive = (
        (input_fn is not None or _is_interactive_tty()) and not flag_download and not flag_no_download
    )

    started_jobs: list[DownloadJob] = []
    if flag_download and matched.repo_id and active_job is None:
        started_jobs = start_downloads_for_missing([matched], cfg, args)
    elif interactive and matched.repo_id and active_job is None:
        if _prompt_yes_no(
            f"Download '{matched.display_id}' in the background via hf CLI into {cfg.hf_cache / 'hub'}?",
            reader=reader,
            default=False,
        ):
            started_jobs = start_downloads_for_missing([matched], cfg, args)
    elif not interactive and not flag_download and active_job is None:
        print(f"  Download manually: {format_models_add_command(matched)}", file=sys.stderr)

    any_download_active = bool(started_jobs or active_job is not None)

    # Offer cached models on the currently running engine first, then other engines with cached models.
    alternatives: list[tuple[str, str, str | None]] = []  # (label, action, value)
    for lm in live_models:
        alternatives.append(
            (f"Load cached model on {live_engine}: {lm.id} [{lm.status}]", "load_model", lm.id)
        )
    for alt_target in ("radiance", "llama-rocm", "llama-vulkan"):
        if alt_target in engine_targets:
            continue
        alt_check = all_checks[alt_target]
        if alt_check.available:
            names = ", ".join(a.display_id for a in alt_check.available)
            alternatives.append((f"Switch to {alt_target} (cached: {names})", "switch_target", alt_target))

    if interactive:
        if alternatives:
            print("\nAvailable cached alternatives:", file=sys.stderr)
            for idx, (label, _, _) in enumerate(alternatives, start=1):
                print(f"  {idx}. {label}", file=sys.stderr)
            choice = _prompt_choice(
                "Start/load an alternative available model or engine?",
                len(alternatives),
                reader=reader,
            )
            if choice is not None:
                _, act, val = alternatives[choice - 1]
                if act == "load_model":
                    return MissingModelResolution(
                        action="load_model", model_id=val, downloads_started=started_jobs
                    )
                return MissingModelResolution(
                    action="switch_target", target=val, downloads_started=started_jobs
                )
        else:
            print(
                f"No alternative cached models or engines are currently available in {cfg.hf_cache / 'hub'}.",
                file=sys.stderr,
            )

        if any_download_active:
            print(
                "Background download(s) will continue; radiance.yaml / presets.ini will update "
                "automatically once complete."
            )
        else:
            print(f"Exiting without loading '{matched.display_id}'.")
        return MissingModelResolution(action="exit_clean", downloads_started=started_jobs)

    if any_download_active:
        print(
            "Background download(s) running; radiance.yaml / presets.ini will update "
            "automatically once complete."
        )
    else:
        print(
            f"Model '{matched.display_id}' is not cached in {cfg.hf_cache / 'hub'}; exiting.",
            file=sys.stderr,
        )
    return MissingModelResolution(action="exit_clean", downloads_started=started_jobs)


def _effective_mem_limit_mib(
    args: argparse.Namespace,
    cfg: MasterConfig | None,
    hw: Any,
    *,
    engine: str | None = None,
) -> int | None:
    max_ram_gb = getattr(args, "max_ram_gb", None)
    if max_ram_gb is not None:
        return None if max_ram_gb <= 0 else round(max_ram_gb * 1024)
    if cfg is not None:
        if engine == "radiance":
            return get_radiance_container_ram_mib(cfg)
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
