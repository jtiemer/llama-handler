"""Container runtime autodetection (podman/docker), lifecycle, command builders, and safe engine switching."""

from __future__ import annotations

import errno
import grp
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from llama_handler.common import (
    DEFAULT_RADIANCE_API_KEY_ENV,
    TARGETS,
    die,
    run_cmd,
)
from llama_handler.config import (
    MasterConfig,
    bundled_data_path,
    get_radiance_container_ram_mib,
    get_radiance_image,
    get_radiance_seccomp,
    resolve_seccomp_opt,
)
from llama_handler.engines import (
    check_engine_busy,
    detect_live_engine,
    get_radiance_api_key,
)
from llama_handler.hardware import HardwareProfile
from llama_handler.lifecycle import (
    container_log_command,
    lifecycle_stop,
    quadlet_create_command,
    quadlet_info,
    quadlet_unit_exists,
)

_RUNTIME_OVERRIDE: str | None = None


def set_runtime_override(preferred: str | None) -> None:
    """Set an explicit CLI runtime override (`podman`, `docker`, or `auto`/None)."""
    global _RUNTIME_OVERRIDE
    _RUNTIME_OVERRIDE = None if (not preferred or preferred == "auto") else preferred


def detect_runtime(preferred: str | None = None) -> str:
    """Detect container runtime: podman preferred, docker fallback.

    Honors an explicit `preferred` argument (`podman` or `docker`) or
    `LLAMA_HANDLER_RUNTIME` env var when set to a concrete runtime name.
    """
    choice = preferred or _RUNTIME_OVERRIDE or os.environ.get("LLAMA_HANDLER_RUNTIME", "auto")
    if choice in {"podman", "docker"}:
        if shutil.which(choice):
            return choice
        die(f"requested container runtime '{choice}' not found on PATH")
    if choice != "auto":
        die(f"invalid container runtime '{choice}' (expected: auto, podman, docker)")

    for candidate in ("podman", "docker"):
        if shutil.which(candidate):
            return candidate
    die("no supported container runtime found on PATH (install podman or docker)")


def get_runtime() -> str:
    return detect_runtime()


def _gpu_group_opts(runtime: str) -> list[str]:
    """Runtime-specific GPU device group flags for `/dev/kfd` + `/dev/dri` access."""
    if runtime == "podman":
        return ["--annotation", "run.oci.keep_original_groups=1"]
    opts: list[str] = []
    for gname in ("render", "video"):
        try:
            gid = grp.getgrnam(gname).gr_gid
            opts.extend(["--group-add", str(gid)])
        except KeyError:
            continue
    return opts


def image_name_from_info(info: dict[str, Any], fallback: str) -> str:
    """Extract container image name across podman (`ImageName`) and docker (`Config.Image`)."""
    img = info.get("ImageName") or (info.get("Config") or {}).get("Image")
    return str(img) if img else fallback


def _missing_container_error(output: str) -> bool:
    output = output.lower()
    return (
        "no such container" in output
        or "no such object" in output
        or ("container" in output and ("does not exist" in output or "not found" in output))
    )


def container_exists(name: str) -> bool:
    rt = get_runtime()
    if rt == "podman" and quadlet_unit_exists(name):
        return True
    cmd = [rt, "container", "exists" if rt == "podman" else "inspect", name]
    res = run_cmd(cmd, capture=True, check=False)
    if res is None:
        return False
    returncode = getattr(res, "returncode", 1)
    if returncode is None:
        returncode = 1
    if returncode == 0:
        return True
    output = ((getattr(res, "stdout", "") or "") + (getattr(res, "stderr", "") or "")).strip()
    if (returncode == 1 and not output) or (returncode in {1, 125} and _missing_container_error(output)):
        return False
    raise subprocess.CalledProcessError(
        returncode,
        cmd,
        output=getattr(res, "stdout", "") or "",
        stderr=getattr(res, "stderr", "") or "",
    )


def _inspect_container(name: str, runtime: str, *, allow_missing: bool) -> dict[str, Any] | None:
    cmd = [runtime, "inspect", name]
    res = run_cmd(cmd, capture=True, check=False)
    if res.returncode != 0:
        output = ((res.stdout or "") + (res.stderr or "")).lower()
        if allow_missing and _missing_container_error(output):
            return None
        raise subprocess.CalledProcessError(
            res.returncode,
            cmd,
            output=res.stdout or "",
            stderr=res.stderr or "",
        )
    data = json.loads(res.stdout)
    return data[0] if data else None


def container_info(name: str) -> dict[str, Any] | None:
    rt = get_runtime()
    if rt == "podman" and quadlet_unit_exists(name):
        info = _inspect_container(name, rt, allow_missing=True)
        if info is None:
            return quadlet_info(name, runner=run_cmd)
        create_command = quadlet_create_command(name)
        if create_command:
            info.setdefault("Config", {})["CreateCommand"] = create_command
        return info
    if not container_exists(name):
        return None
    return _inspect_container(name, rt, allow_missing=False)


def host_ports_from_info(info: dict[str, Any]) -> list[int]:
    """Host-side published ports from a `podman`/`docker inspect` document.

    Also inspects `--network host` containers (e.g. Radiance) by reading
    recorded `llama-handler.port` labels when no NAT bindings exist.
    """
    ports = info.get("NetworkSettings", {}).get("Ports") or {}
    result: list[int] = []
    for bindings in ports.values():
        for binding in bindings or []:
            host_port = binding.get("HostPort")
            if host_port:
                try:
                    result.append(int(host_port))
                except ValueError:
                    continue
    if result:
        return sorted(set(result))

    labels = info.get("Config", {}).get("Labels") or {}
    label_port = labels.get("llama-handler.port")
    if label_port:
        try:
            return [int(label_port)]
        except ValueError:
            pass
    return []


def print_container_logs(name: str, tail: int = 30) -> None:
    rt = get_runtime()
    res = run_cmd(
        container_log_command(name, runtime=rt, tail=tail, runner=run_cmd),
        capture=True,
        check=False,
    )
    out = ((res.stdout or "") + (res.stderr or "")).strip()
    if out:
        print(f"--- last {tail} log lines of '{name}' ---", file=sys.stderr)
        print(out, file=sys.stderr)


def find_running_targets(exclude: str | None = None) -> list[tuple[str, dict[str, Any]]]:
    """Return `[(target_name, inspect_info), ...]` for all running managed containers."""
    running: list[tuple[str, dict[str, Any]]] = []
    for target, cfg in TARGETS.items():
        if target == exclude:
            continue
        info = container_info(cfg["container"])
        if info and info.get("State", {}).get("Running"):
            running.append((target, info))
    return running


def preflight_port_and_engine(
    host: str,
    port: int,
) -> tuple[int, str | None]:
    """Detect the live engine on `host:port`, falling back to any running container's port.

    Returns `(effective_port, engine)` where `engine` is `"llama"`, `"radiance"`, or `None`.
    """
    engine = detect_live_engine(host, port)
    if engine is not None:
        return port, engine

    for target, info in find_running_targets():
        for candidate_port in host_ports_from_info(info):
            if candidate_port == port:
                continue
            cand_engine = detect_live_engine(host, candidate_port)
            if cand_engine is not None:
                cname = TARGETS[target]["container"]
                print(
                    f"Note: port {port} is unreachable; using port {candidate_port} published by '{cname}'.",
                    file=sys.stderr,
                )
                return candidate_port, cand_engine
    return port, None


def probe_tcp_port(host: str, port: int) -> str:
    """Inspect local TCP bind state for `(host, port)`: `'free'`, `'time_wait'`, or `'in_use'`.

    Distinguishes an active `LISTEN` socket (`'in_use'`) from lingering kernel
    `TIME_WAIT` sockets (`'time_wait'`) by comparing bind without vs with
    `SO_REUSEADDR`.
    """
    bind_host = host if host in {"127.0.0.1", "0.0.0.0"} else "127.0.0.1"  # noqa: S104 - local probe only
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s1:
        try:
            s1.bind((bind_host, port))
            return "free"
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                return "free"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
        s2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s2.bind((bind_host, port))
            return "time_wait"
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return "in_use"
            return "free"


def wait_for_port_free(
    host: str,
    port: int,
    *,
    time_wait_timeout: float = 65.0,
    in_use_timeout: float = 5.0,
    poll_interval: float = 0.5,
) -> None:
    """Wait for `(host, port)` to become bindable before starting a container.

    Returns immediately when free. Tolerates brief socket teardown (`in_use`)
    up to `in_use_timeout` and kernel TCP `TIME_WAIT` up to `time_wait_timeout`
    with clear stderr status messages.
    """
    state = probe_tcp_port(host, port)
    if state == "free":
        return

    t0 = time.monotonic()
    announced_tw = False
    announced_in_use = False
    in_use_deadline = t0 + in_use_timeout
    tw_deadline = t0 + time_wait_timeout

    while True:
        if state == "free":
            if announced_tw or announced_in_use:
                print(f"Port {host}:{port} is now free.", file=sys.stderr)
            return

        now = time.monotonic()
        if state == "in_use":
            if not announced_in_use:
                print(
                    f"Waiting briefly for {host}:{port} to be released by previous process...",
                    file=sys.stderr,
                )
                announced_in_use = True
            if now >= in_use_deadline:
                die(
                    f"port {host}:{port} is already in use by another listening process "
                    "(stop the conflicting process or pass --port <other>)"
                )
        else:  # "time_wait"
            if not announced_tw:
                print(
                    f"Waiting for {host}:{port} to clear lingering TCP TIME_WAIT sockets before starting...",
                    file=sys.stderr,
                )
                announced_tw = True
            if now >= tw_deadline:
                die(
                    f"port {host}:{port} remained in TCP TIME_WAIT after {int(time_wait_timeout)}s; "
                    "retry in a moment or pass --port <other>"
                )

        time.sleep(poll_interval)
        state = probe_tcp_port(host, port)


def stop_other_running_targets(
    desired_target: str,
    host: str,
    default_port: int,
    *,
    force: bool = False,
) -> None:
    """Stop any other running managed container if idle; fail with warning if busy.

    If `force=True`, stop even when active requests are detected.
    """
    others = find_running_targets(exclude=desired_target)
    if not others:
        return

    rt = get_runtime()
    for other_target, info in others:
        cfg = TARGETS[other_target]
        cname = cfg["container"]
        other_engine = cfg["engine"]
        ports = host_ports_from_info(info)
        probe_port = ports[0] if ports else default_port

        busy = check_engine_busy(host, probe_port, other_engine)
        if busy.busy and not force:
            detail_str = "; ".join(busy.details) if busy.details else f"{busy.in_flight} active request(s)"
            print(
                f"Warning: '{cname}' ({other_target}) is currently BUSY ({detail_str}).",
                file=sys.stderr,
            )
            die(
                f"refusing to stop busy container '{cname}' to start '{desired_target}'. "
                "Wait for requests to finish, or pass --force to stop it anyway."
            )

        if busy.busy and force:
            detail_str = "; ".join(busy.details) if busy.details else f"{busy.in_flight} active request(s)"
            print(
                f"Warning: --force specified; stopping busy container '{cname}' ({detail_str})...",
                file=sys.stderr,
            )
        else:
            print(f"Stopping idle container '{cname}' ({other_target}) before starting '{desired_target}'...")
        lifecycle_stop(cname, runtime=rt, runner=run_cmd)


def rewrite_create_command(
    saved_cmd: list[str],
    *,
    start: bool = True,
    old_image: str | None = None,
    new_image: str | None = None,
) -> list[str]:
    """Rewrite a saved Podman `CreateCommand` to toggle `run -d` vs `create` and update its image."""
    cmd = list(saved_cmd)
    if len(cmd) < 2:
        return cmd

    def _matches_image(tok: str, ref: str) -> bool:
        if tok == ref:
            return True
        if ref.startswith("docker.io/") and tok == ref[len("docker.io/") :]:
            return True
        return tok.startswith("docker.io/") and tok[len("docker.io/") :] == ref

    # Locate the image argument index first so we only rewrite flags before it (never engine args).
    img_idx: int | None = None
    if old_image:
        for i in range(2, len(cmd)):
            if _matches_image(cmd[i], old_image):
                img_idx = i
                break

    if new_image and img_idx is not None:
        cmd[img_idx] = new_image

    subcmd = cmd[1]
    if not start and subcmd == "run":
        cmd[1] = "create"
        # Strip `-d` / `--detach` flags before the image argument.
        limit = img_idx if img_idx is not None else len(cmd)
        rewritten = cmd[:2]
        for tok in cmd[2:limit]:
            if tok in {"-d", "--detach"}:
                continue
            rewritten.append(tok)
        rewritten.extend(cmd[limit:])
        return rewritten

    if start and subcmd == "create":
        cmd[1] = "run"
        cmd.insert(2, "-d")
        return cmd

    return cmd


def build_llama_create_cmd(
    target: str,
    *,
    port: int,
    hf_cache: Path,
    preset_file: str,
    models_max: int | None,
    memory_margin: int | None,
    extra_args: list[str],
    lan: bool = False,
    restart: str | None = None,
    hardware: HardwareProfile | None = None,
    memory_limit_mib: int | None = None,
    webui_config_path: Path | None = None,
    no_webui: bool = False,
    runtime: str | None = None,
    start: bool = True,
    image_override: str | None = None,
    gpu_index: str | None = None,
    network: str | None = None,
) -> list[str]:
    """Build `<runtime> run -d ...` (or `create ...` when `start=False`) argv for llama.cpp."""
    rt = runtime or get_runtime()
    cfg = TARGETS[target]
    image = image_override or cfg["image"]
    cache_path = str(hf_cache.expanduser().resolve())
    cpu_only = bool(gpu_index and gpu_index.strip().lower() == "cpu")
    cmd: list[str] = [rt, "run", "-d"] if start else [rt, "create"]
    cmd.extend(
        [
            "--name",
            cfg["container"],
            "--label",
            f"llama-handler.target={target}",
            "--label",
            f"llama-handler.port={port}",
        ]
    )
    if not cpu_only:
        for dev in cfg["devices"]:
            cmd.extend(["--device", dev])
        if cfg.get("needs_gpu_groups"):
            cmd.extend(_gpu_group_opts(rt))
    cmd.extend(cfg["run_opts"])

    # Hardware-specific env vars (e.g., Strix Halo unified-memory ROCm tuning).
    if not cpu_only and hardware is not None and target == "llama-rocm":
        for k, v in hardware.llama_extra_env.items():
            cmd.extend(["-e", f"{k}={v}"])

    # Unified GPU/device selection across llama-rocm and llama-vulkan.
    if gpu_index is not None:
        gpu_tok = gpu_index.strip()
        if gpu_tok and gpu_tok.lower() not in {"auto", "apu", "cpu"}:
            if target == "llama-rocm":
                cmd.extend(["-e", f"ROCR_VISIBLE_DEVICES={gpu_tok}"])
            elif target == "llama-vulkan":
                cmd.extend(["-e", f"GGML_VK_VISIBLE_DEVICES={gpu_tok}"])

    if restart:
        cmd.extend(["--restart", restart])

    if network:
        cmd.extend(["--network", network])

    if memory_limit_mib is not None and memory_limit_mib > 0:
        cmd.extend(["--memory", f"{memory_limit_mib}m"])

    resolved_webui: Path | None = (
        webui_config_path.expanduser().resolve() if webui_config_path is not None and not no_webui else None
    )
    if resolved_webui is not None:
        # Mount parent directory (not a single file) so atomic os.replace() re-renders stay visible live.
        cmd.extend(["-v", f"{resolved_webui.parent}:/etc/llama-handler:ro"])

    cmd.extend(
        [
            "-e",
            "HF_HUB_OFFLINE=1",
            "-v",
            f"{cache_path}:/root/.cache/huggingface:ro",
            "-p",
            f"{port}:8080" if lan else f"127.0.0.1:{port}:8080",
            image,
            "--models-preset",
            f"/root/.cache/huggingface/{preset_file}",
            "--host",
            "0.0.0.0",  # noqa: S104 - container-internal bind; host port is 127.0.0.1 unless --lan
        ]
    )
    if no_webui:
        cmd.append("--no-webui")
    elif resolved_webui is not None:
        cmd.extend(["--webui-config-file", f"/etc/llama-handler/{resolved_webui.name}"])
    if lan:
        print(
            "Warning: --lan binds the API to 0.0.0.0; llama-server has no API authentication.",
            file=sys.stderr,
        )
    if restart and rt == "podman":
        print(
            "Note: --restart requires the podman-restart service to be enabled "
            "(rootless: `systemctl --user enable --now podman-restart.service`).",
            file=sys.stderr,
        )
    if models_max is not None:
        cmd.extend(["--models-max", str(models_max)])
    if memory_margin is not None and memory_margin > 0:
        cmd.extend(["--models-memory-margin", str(memory_margin)])
    if cpu_only:
        cmd.extend(["--n-gpu-layers", "0"])
    for extra in extra_args:
        cmd.extend(shlex.split(extra))
    return cmd


def build_radiance_create_cmd(
    *,
    port: int,
    hf_cache: Path,
    radiance_config: Path,
    cfg: MasterConfig | None = None,
    lan: bool = False,
    restart: str | None = None,
    gpu_index: str | None = None,
    seccomp: str | None = None,
    extra_args: list[str] | None = None,
    allow_keyless_lan: bool = False,
    memory_limit_mib: int | None = None,
    runtime: str | None = None,
    start: bool = True,
    image_override: str | None = None,
    network: str | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Build `<runtime> run -d ...` (or `create ...` when `start=False`) argv for `radiance`.

    By default uses `--network host` so Radiance's loopback operator check works
    seamlessly without NAT masking the peer address, while binding `127.0.0.1`
    (or `0.0.0.0` with `--lan`). When a user-defined bridge `network` (e.g.
    `llama-paddock` for a Caddy TLS reverse proxy) is specified, Radiance attaches to
    that network and publishes its host port strictly on `127.0.0.1` unless
    `--lan` is passed.
    """
    rt = runtime or get_runtime()
    tcfg = TARGETS["radiance"]
    image = image_override or get_radiance_image(cfg)
    seccomp_setting = seccomp or get_radiance_seccomp(cfg)
    seccomp_opt = resolve_seccomp_opt(seccomp_setting)

    api_key = get_radiance_api_key()
    if lan and not api_key and not allow_keyless_lan:
        die(
            f"--lan with Radiance requires {DEFAULT_RADIANCE_API_KEY_ENV} to be set in your environment "
            "(or pass --allow-keyless-lan on a trusted LAN)."
        )
    if lan and not api_key and allow_keyless_lan:
        print(
            "Warning: --lan without RADIANCE_API_KEY exposes Radiance on 0.0.0.0 without authentication.",
            file=sys.stderr,
        )

    hub_path = str(hf_cache.expanduser().resolve() / "hub")
    rad_cfg_resolved = radiance_config.expanduser().resolve()
    rad_cfg_dir = str(rad_cfg_resolved.parent)
    rad_cfg_container_path = f"/etc/radiance/{rad_cfg_resolved.name}"
    data_dir = str(bundled_data_path("gemma3.jinja").parent.resolve())

    bridge_network = bool(network and network != "host")
    effective_net = network if bridge_network else "host"

    cmd: list[str] = [rt, "run", "-d"] if start else [rt, "create"]
    cmd.extend(
        [
            "--name",
            tcfg["container"],
            "--label",
            "llama-handler.target=radiance",
            "--label",
            f"llama-handler.port={port}",
            "--network",
            effective_net,
            "--stop-timeout",
            "60",
        ]
    )
    if bridge_network:
        cmd.extend(["-p", f"{port}:{port}" if lan else f"127.0.0.1:{port}:{port}"])
        if not api_key:
            print(
                f"Note: running Radiance on bridge network '{effective_net}' without "
                f"{DEFAULT_RADIANCE_API_KEY_ENV}; inference routes (/v1/*) work normally, "
                f"while /admin/* routes require {DEFAULT_RADIANCE_API_KEY_ENV} due to container NAT.",
                file=sys.stderr,
            )
    for dev in tcfg["devices"]:
        cmd.extend(["--device", dev])
    if tcfg.get("needs_gpu_groups"):
        cmd.extend(_gpu_group_opts(rt))
    cmd.extend(tcfg["run_opts"])
    cmd.extend(["--security-opt", seccomp_opt])

    if restart:
        cmd.extend(["--restart", restart])
        if rt == "podman":
            print(
                "Note: --restart requires the podman-restart service to be enabled "
                "(rootless: `systemctl --user enable --now podman-restart.service`).",
                file=sys.stderr,
            )

    eff_mem = memory_limit_mib
    if eff_mem is None and cfg is not None:
        eff_mem = get_radiance_container_ram_mib(cfg)
    if eff_mem is not None and eff_mem > 0:
        cmd.extend(["--memory", f"{eff_mem}m"])

    if api_key:
        # Pass via -e NAME (reads from current process env so key stays out of CreateCommand argv!)
        cmd.extend(["-e", DEFAULT_RADIANCE_API_KEY_ENV])

    # GPU selection (e.g. ROCR_VISIBLE_DEVICES=0)
    effective_gpu = gpu_index
    if effective_gpu is None and cfg is not None:
        rad_sec = cfg.raw.get("radiance") or {}
        if isinstance(rad_sec, dict) and rad_sec.get("gpu") is not None:
            effective_gpu = str(rad_sec["gpu"])
    if effective_gpu is None:
        effective_gpu = os.environ.get("RADIANCE_GPU")
    if effective_gpu is not None:
        gpu_tok = str(effective_gpu).strip()
        if gpu_tok.lower() == "cpu":
            die("Radiance requires an AMD ROCm GPU; `--gpu cpu` is only supported on llama-rocm/llama-vulkan")
        if gpu_tok and gpu_tok.lower() not in {"auto", "apu"}:
            cmd.extend(["-e", f"ROCR_VISIBLE_DEVICES={gpu_tok}"])

    # Mount HF hub cache read-only at /models (relative symlinks inside hub/ stay valid).
    # Mount generated radiance config directory read-only at /etc/radiance so atomic
    # os.replace() updates remain visible to live /admin/reload without container restart.
    # Mount bundled chat templates read-only at /chat-templates.
    # Keep HF_HUB_OFFLINE=1 so Radiance never downloads weights internally.
    # Optional read-only sysfs PCIe max_link_width mask for asymmetric-link boards
    # (prevents rad_rank_cards() from inverting VRAM-balancing expert-split onto a display x16 card).
    pcie_mounts: list[str] = []
    if cfg is not None:
        rad_sec = cfg.raw.get("radiance")
        mask_cfg = rad_sec.get("pcie_link_width_mask") if isinstance(rad_sec, dict) else None
        if isinstance(mask_cfg, dict):
            raw_paths = mask_cfg.get("sysfs_paths") or []
            if isinstance(raw_paths, list) and raw_paths:
                raw_width = mask_cfg.get("width", 16)
                if isinstance(raw_width, bool) or not isinstance(raw_width, int) or raw_width <= 0:
                    die(
                        f"invalid radiance.pcie_link_width_mask.width: "
                        f"{raw_width!r} (expected positive integer)"
                    )
                mask_file = rad_cfg_resolved.parent / f"pcie_max_link_width_{raw_width}"
                if not dry_run:
                    rad_cfg_resolved.parent.mkdir(parents=True, exist_ok=True)
                    mask_file.write_text(f"{raw_width}\n", encoding="utf-8")
                for raw_dest in raw_paths:
                    dest = str(raw_dest).strip()
                    if not (dest.startswith("/sys/devices/") and dest.endswith("/max_link_width")):
                        die(
                            f"invalid radiance.pcie_link_width_mask.sysfs_paths entry {dest!r} "
                            "(must start with '/sys/devices/' and end with '/max_link_width')"
                        )
                    if not Path(dest).exists():
                        print(
                            f"Warning: radiance.pcie_link_width_mask: "
                            f"skipping missing host sysfs path {dest}",
                            file=sys.stderr,
                        )
                        continue
                    pcie_mounts.extend(
                        ["--mount", f"type=bind,source={mask_file},destination={dest},ro=true"]
                    )

    cmd.extend(
        [
            "-e",
            "HF_HUB_OFFLINE=1",
            "-v",
            f"{hub_path}:/models:ro",
            "-v",
            f"{rad_cfg_dir}:/etc/radiance:ro",
            "-v",
            f"{data_dir}:/chat-templates:ro",
            *pcie_mounts,
            image,
            "--config",
            rad_cfg_container_path,
        ]
    )

    for extra in extra_args or []:
        cmd.extend(shlex.split(extra))
    return cmd
