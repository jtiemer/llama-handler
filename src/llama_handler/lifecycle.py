"""Internal container lifecycle backend.

The CLI keeps its existing commands. Podman with a working user systemd manager
uses Quadlet; Docker and non-systemd Podman hosts keep direct runtime commands.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llama_handler.common import die, run_cmd

Runner = Callable[..., Any]

_DESCRIPTION = "llama-handler managed container"
_RESTART_COMMENT = "# llama-handler-restart="
_NATIVE_QUADLET_ARGS = {
    "Network": "--network",
    "PublishPort": "--publish",
    "Volume": "--volume",
    "Env": "--env",
    "Label": "--label",
    "Device": "--device",
    "Annotation": "--annotation",
    "GroupAdd": "--group-add",
    "AddHost": "--add-host",
}


def _config_home(home: Path | None = None) -> Path:
    if home is not None:
        return home / ".config"
    return Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))


def quadlet_path(name: str, *, home: Path | None = None) -> Path:
    return _config_home(home) / "containers" / "systemd" / f"{name}.container"


def _metadata_path(name: str, *, home: Path | None = None) -> Path:
    return _config_home(home) / "llama-handler" / "lifecycle" / f"{name}.json"


def service_name(name: str) -> str:
    return f"{name}.service"


def quadlet_unit_exists(name: str, *, home: Path | None = None) -> bool:
    """Return true only for units owned by this lifecycle backend."""
    path = quadlet_path(name, home=home)
    if not path.is_file():
        return False
    if _metadata_path(name, home=home).is_file():
        return True
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return False
    return f"Description={_DESCRIPTION} " in text


def _foreign_quadlet_unit_exists(name: str, *, home: Path | None = None) -> bool:
    path = quadlet_path(name, home=home)
    return path.is_file() and not quadlet_unit_exists(name, home=home)


def _output(proc: Any) -> str:
    if proc is None:
        return ""
    return ((getattr(proc, "stdout", "") or "") + "\n" + (getattr(proc, "stderr", "") or "")).strip()


def quadlet_available(runtime: str, *, runner: Runner | None = None) -> bool:
    """Return whether this runtime can use a rootless Quadlet service."""
    if runtime != "podman" or shutil.which("systemctl") is None:
        return False
    run = runner or run_cmd
    proc = run(["systemctl", "--user", "is-system-running"], capture=True, check=False)
    states = {line.strip() for line in _output(proc).splitlines()}
    return bool(states & {"running", "degraded"})


def _atomic_write(path: Path, content: str, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _image_matches(arg: str, image: str) -> bool:
    if arg == image:
        return True
    if image.startswith("docker.io/") and arg == image[len("docker.io/") :]:
        return True
    return arg.startswith("docker.io/") and arg[len("docker.io/") :] == image


def _publish_bindings(values: list[str]) -> list[dict[str, str]]:
    bindings: list[dict[str, str]] = []
    for raw in values:
        value = raw.split("/", 1)[0]
        parts = value.rsplit(":", 2)
        if len(parts) == 3:
            host_ip, host_port, container_port = parts
        elif len(parts) == 2:
            host_ip = ""
            host_port, container_port = parts
        else:
            continue
        if host_port.isdigit() and container_port.isdigit():
            bindings.append({"host_ip": host_ip, "host_port": host_port, "container_port": container_port})
    return bindings


def _parse_create_command(cmd: list[str], image: str) -> dict[str, Any]:
    if len(cmd) < 3 or cmd[1] not in {"run", "create"}:
        die(f"Quadlet lifecycle requires a podman run/create command, got: {shlex.join(cmd)}")
    image_index = next((i for i in range(2, len(cmd)) if _image_matches(cmd[i], image)), None)
    if image_index is None:
        die(f"could not locate image {image!r} in create command: {shlex.join(cmd)}")

    run_args = cmd[2:image_index]
    engine_args = cmd[image_index + 1 :]
    kept: list[str] = []
    labels: dict[str, str] = {}
    publishes: list[str] = []
    restart: str | None = None
    i = 0
    while i < len(run_args):
        arg = run_args[i]
        if arg in {"-d", "--detach"}:
            i += 1
            continue
        if arg == "--name" or arg.startswith("--name="):
            i += 2 if arg == "--name" else 1
            continue
        if arg == "--restart" or arg.startswith("--restart="):
            if arg == "--restart":
                if i + 1 >= len(run_args):
                    die("--restart requires a policy in the create command")
                restart = run_args[i + 1]
                i += 2
            else:
                restart = arg.split("=", 1)[1]
                i += 1
            continue
        if arg in {"--label", "-p", "--publish"}:
            if i + 1 >= len(run_args):
                die(f"{arg} requires a value in the create command")
            value = run_args[i + 1]
            if arg == "--label":
                key, sep, val = value.partition("=")
                labels[key] = val if sep else ""
            else:
                publishes.append(value)
        elif arg.startswith("--label="):
            key, _, val = arg[len("--label=") :].partition("=")
            labels[key] = val
        elif arg.startswith("--publish="):
            publishes.append(arg.split("=", 1)[1])
        kept.append(arg)
        i += 1

    return {
        "run_args": kept,
        "engine_args": engine_args,
        "restart": restart,
        "labels": labels,
        "ports": _publish_bindings(publishes),
    }


def render_quadlet(
    cmd: list[str],
    *,
    name: str,
    image: str,
    restart: str | None = None,
    boot: bool = True,
) -> str:
    """Translate an existing create argv without dropping runtime-specific options."""
    parsed = _parse_create_command(cmd, image)
    policy = restart if restart is not None else parsed["restart"]
    if policy is None:
        policy = "no"
    if policy not in {"always", "on-failure", "no", "unless-stopped"}:
        die(f"unsupported container restart policy: {policy!r}")
    service_policy = "always" if policy == "unless-stopped" else policy
    lines = [
        "[Unit]",
        f"Description={_DESCRIPTION} {name}",
        f"{_RESTART_COMMENT}{policy}",
        "",
        "[Container]",
        f"ContainerName={name}",
        f"Image={image}",
    ]
    lines.extend(f"PodmanArgs={shlex.quote(arg)}" for arg in parsed["run_args"])
    if parsed["engine_args"]:
        lines.append(f"Exec={shlex.join(parsed['engine_args'])}")
    lines.extend(
        [
            "",
            "[Service]",
            f"Restart={service_policy}",
            "RestartSec=5",
            "TimeoutStartSec=90",
        ]
    )
    if boot:
        lines.extend(["", "[Install]", "WantedBy=default.target"])
    lines.append("")
    return "\n".join(lines)


def _metadata_from_unit(name: str, *, home: Path | None = None) -> dict[str, Any] | None:
    """Recover replay metadata from an owned unit, without inventing foreign units."""
    if not quadlet_unit_exists(name, home=home):
        return None
    path = quadlet_path(name, home=home)
    section = ""
    image = ""
    args: list[str] = []
    engine_args: list[str] = []
    native_args: list[str] = []
    restart: str | None = None
    service_restart: str | None = None
    unsupported = False
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(_RESTART_COMMENT):
                restart = line.split("=", 1)[1]
                continue
            if line.startswith("#"):
                continue
            if line.startswith("["):
                section = line
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            if section == "[Container]":
                if key == "Image":
                    image = value
                elif key == "ContainerName":
                    continue
                elif key == "PodmanArgs":
                    args.extend(shlex.split(value))
                elif key == "Exec":
                    engine_args.extend(shlex.split(value))
                elif key in _NATIVE_QUADLET_ARGS:
                    native_args.extend([_NATIVE_QUADLET_ARGS[key], value])
                else:
                    unsupported = True
            elif section == "[Service]" and key == "Restart":
                service_restart = value
    except (OSError, ValueError):
        return None
    if not image or unsupported:
        return None
    if restart is None:
        restart = {
            "always": "always",
            "on-failure": "on-failure",
            "no": "no",
        }.get(service_restart or "")
    cmd = ["podman", "run", "-d", "--name", name, *native_args, *args]
    if restart:
        cmd.extend(["--restart", restart])
    cmd.extend([image, *engine_args])
    parsed = _parse_create_command(cmd, image)
    return {
        "create_command": cmd,
        "image": image,
        "restart": restart or parsed["restart"],
        "labels": parsed["labels"],
        "ports": parsed["ports"],
    }


def _read_metadata(name: str, *, home: Path | None = None) -> dict[str, Any] | None:
    if not quadlet_unit_exists(name, home=home):
        return None
    path = _metadata_path(name, home=home)
    if not path.is_file():
        return _metadata_from_unit(name, home=home)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _metadata_from_unit(name, home=home)
    return value if isinstance(value, dict) else None


def install_quadlet(
    cmd: list[str],
    *,
    name: str,
    image: str,
    restart: str | None = None,
    start: bool = True,
    home: Path | None = None,
    runner: Runner | None = None,
) -> Path:
    parsed = _parse_create_command(cmd, image)
    policy = restart if restart is not None else parsed["restart"]
    effective_policy = policy or "no"
    boot_enabled = start and effective_policy in {"always", "unless-stopped"}
    metadata = {
        "create_command": list(cmd),
        "image": image,
        "restart": policy,
        "boot_enabled": boot_enabled,
        "labels": parsed["labels"],
        "ports": parsed["ports"],
    }
    path = quadlet_path(name, home=home)
    if _foreign_quadlet_unit_exists(name, home=home):
        die(f"refusing to overwrite unmanaged Quadlet unit: {path}")
    _atomic_write(
        path,
        render_quadlet(cmd, name=name, image=image, restart=restart, boot=boot_enabled),
        0o644,
    )
    _atomic_write(_metadata_path(name, home=home), json.dumps(metadata, indent=2) + "\n", 0o600)
    run = runner or run_cmd
    run(["systemctl", "--user", "daemon-reload"], capture=True, check=True)
    # Quadlet services are generated/transient; `systemctl enable` is not valid for them.
    if start:
        run(["systemctl", "--user", "start", service_name(name)], capture=True, check=True)
    return path


def quadlet_create_command(name: str, *, home: Path | None = None) -> list[str] | None:
    metadata = _read_metadata(name, home=home)
    if metadata is None:
        return None
    cmd = metadata.get("create_command")
    return list(cmd) if isinstance(cmd, list) else None


def _write_unit_boot(name: str, *, boot: bool, home: Path | None = None) -> None:
    metadata = _read_metadata(name, home=home)
    if metadata is None:
        return
    cmd = metadata.get("create_command")
    image = metadata.get("image")
    if not isinstance(cmd, list) or not isinstance(image, str) or not image:
        return
    parsed = _parse_create_command(cmd, image)
    policy = metadata.get("restart") or parsed["restart"]
    boot_enabled = boot and policy in {"always", "unless-stopped"}
    _atomic_write(
        quadlet_path(name, home=home),
        render_quadlet(cmd, name=name, image=image, restart=policy, boot=boot_enabled),
        0o644,
    )


def _image_id(image: str, run: Runner) -> str | None:
    if not image:
        return None
    proc = run(["podman", "image", "inspect", image], capture=True, check=False)
    if proc is None or getattr(proc, "returncode", 1) != 0:
        return None
    try:
        data = json.loads(getattr(proc, "stdout", "") or "")
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return None
    value = data[0].get("Id") or data[0].get("ID")
    return str(value) if value else None


def quadlet_info(
    name: str,
    *,
    home: Path | None = None,
    runner: Runner | None = None,
) -> dict[str, Any] | None:
    """Return inspect-shaped state for a stopped or not-yet-started Quadlet unit."""
    metadata = _read_metadata(name, home=home)
    if metadata is None:
        return None
    run = runner or run_cmd
    proc = (
        run(["systemctl", "--user", "is-active", service_name(name)], capture=True, check=False)
        if shutil.which("systemctl") is not None
        else None
    )
    output = _output(proc)
    state = output.splitlines()[0].strip() if output else ""
    running = state in {"active", "activating", "reloading"}
    ports: dict[str, list[dict[str, str]]] = {}
    for binding in metadata.get("ports") or []:
        key = f"{binding['container_port']}/tcp"
        ports.setdefault(key, []).append(
            {"HostIp": binding.get("host_ip", ""), "HostPort": binding["host_port"]}
        )
    image = str(metadata.get("image") or "")
    image_id = _image_id(image, run)
    create_command = metadata.get("create_command")
    return {
        "Name": name,
        "Id": name,
        "Image": image_id,
        "ImageID": image_id,
        "ImageName": image,
        "State": {"Running": running, "Status": "running" if running else "exited"},
        "Config": {
            "Image": image,
            "Labels": metadata.get("labels") or {},
            "CreateCommand": create_command if isinstance(create_command, list) else [],
        },
        "NetworkSettings": {"Ports": ports},
    }


def lifecycle_create(
    cmd: list[str],
    *,
    runtime: str,
    name: str,
    image: str,
    restart: str | None = None,
    start: bool = True,
    home: Path | None = None,
    runner: Runner | None = None,
) -> None:
    run = runner or run_cmd
    if quadlet_available(runtime, runner=run) and not _foreign_quadlet_unit_exists(name, home=home):
        install_quadlet(cmd, name=name, image=image, restart=restart, start=start, home=home, runner=run)
        return
    run(cmd, check=True)


def _direct_command(cmd: list[str] | None, *, start: bool) -> list[str] | None:
    if not cmd or len(cmd) < 2 or cmd[1] not in {"run", "create"}:
        return None
    args = list(cmd[2:])
    if start:
        if not any(arg in {"-d", "--detach"} for arg in args):
            args.insert(0, "-d")
    else:
        args = [arg for arg in args if arg not in {"-d", "--detach"}]
    return [cmd[0], "run" if start else "create", *args]


def _runtime_container_exists(name: str, *, runtime: str, run: Runner) -> bool:
    cmd = [runtime, "container", "exists", name]
    proc = run(cmd, capture=True, check=False)
    if proc is None:
        return True
    returncode = getattr(proc, "returncode", 0) or 0
    if returncode == 0:
        return True
    output = _output(proc).lower()
    missing = (
        "no such container" in output
        or "no such object" in output
        or ("container" in output and ("does not exist" in output or "not found" in output))
    )
    if (returncode == 1 and not output.strip()) or (returncode in {1, 125} and missing):
        return False
    raise subprocess.CalledProcessError(
        returncode,
        cmd,
        output=getattr(proc, "stdout", "") or "",
        stderr=getattr(proc, "stderr", "") or "",
    )


def _apply_direct_restart_policy(name: str, *, runtime: str, cmd: list[str] | None, run: Runner) -> None:
    if not cmd:
        return
    policy = None
    for index, arg in enumerate(cmd):
        if arg == "--restart" and index + 1 < len(cmd):
            policy = cmd[index + 1]
            break
        if arg.startswith("--restart="):
            policy = arg.split("=", 1)[1]
            break
    if policy:
        run([runtime, "update", f"--restart={policy}", name], check=True)


def _discard_quadlet_unit(name: str, *, home: Path | None = None, run: Runner) -> None:
    quadlet_path(name, home=home).unlink(missing_ok=True)
    _metadata_path(name, home=home).unlink(missing_ok=True)
    if shutil.which("systemctl") is not None:
        run(["systemctl", "--user", "daemon-reload"], capture=True, check=False)


def _direct_fallback(name: str, *, runtime: str, home: Path | None, run: Runner, action: str) -> None:
    saved_cmd = quadlet_create_command(name, home=home)
    exists = _runtime_container_exists(name, runtime=runtime, run=run)
    if action == "stop":
        if exists:
            run([runtime, "stop", name], check=True)
            _apply_direct_restart_policy(name, runtime=runtime, cmd=saved_cmd, run=run)
        elif saved_cmd:
            replay = _direct_command(saved_cmd, start=False)
            if replay is not None:
                run(replay, check=True)
    elif exists:
        run([runtime, action, name], check=True)
        _apply_direct_restart_policy(name, runtime=runtime, cmd=saved_cmd, run=run)
    elif saved_cmd:
        replay = _direct_command(saved_cmd, start=True)
        if replay is not None:
            run(replay, check=True)
    else:
        run([runtime, action, name], check=True)
    _discard_quadlet_unit(name, home=home, run=run)


def lifecycle_start(
    name: str, *, runtime: str, home: Path | None = None, runner: Runner | None = None
) -> None:
    run = runner or run_cmd
    had_unit = runtime == "podman" and quadlet_unit_exists(name, home=home)
    if had_unit and quadlet_available(runtime, runner=run):
        _write_unit_boot(name, boot=True, home=home)
        run(["systemctl", "--user", "daemon-reload"], capture=True, check=True)
        run(["systemctl", "--user", "start", service_name(name)], capture=True, check=True)
        return
    if had_unit:
        _direct_fallback(name, runtime=runtime, home=home, run=run, action="start")
        return
    run([runtime, "start", name], check=True)


def lifecycle_stop(
    name: str, *, runtime: str, home: Path | None = None, runner: Runner | None = None
) -> None:
    run = runner or run_cmd
    had_unit = runtime == "podman" and quadlet_unit_exists(name, home=home)
    if had_unit and quadlet_available(runtime, runner=run):
        run(["systemctl", "--user", "stop", service_name(name)], capture=True, check=True)
        # Ignore disable failures for generated units; no enable action is required.
        run(["systemctl", "--user", "disable", service_name(name)], capture=True, check=False)
        _write_unit_boot(name, boot=False, home=home)
        run(["systemctl", "--user", "daemon-reload"], capture=True, check=True)
        return
    if had_unit:
        _direct_fallback(name, runtime=runtime, home=home, run=run, action="stop")
        return
    run([runtime, "stop", name], check=True)


def lifecycle_restart(
    name: str, *, runtime: str, home: Path | None = None, runner: Runner | None = None
) -> None:
    run = runner or run_cmd
    had_unit = runtime == "podman" and quadlet_unit_exists(name, home=home)
    if had_unit and quadlet_available(runtime, runner=run):
        _write_unit_boot(name, boot=True, home=home)
        run(["systemctl", "--user", "daemon-reload"], capture=True, check=True)
        run(["systemctl", "--user", "restart", service_name(name)], capture=True, check=True)
        return
    if had_unit:
        _direct_fallback(name, runtime=runtime, home=home, run=run, action="restart")
        return
    run([runtime, "restart", name], check=True)


def _remove_runtime_container(name: str, *, runtime: str, run: Runner, allow_missing: bool) -> None:
    cmd = [runtime, "rm", "-f", name]
    proc = run(cmd, capture=True, check=False)
    if proc is None:
        return
    returncode = getattr(proc, "returncode", 0) or 0
    if returncode == 0:
        return
    output = _output(proc).lower()
    missing = (
        "no such container" in output
        or "no such object" in output
        or ("container" in output and ("does not exist" in output or "not found" in output))
    )
    if allow_missing and missing:
        return
    raise subprocess.CalledProcessError(
        returncode,
        cmd,
        output=getattr(proc, "stdout", "") or "",
        stderr=getattr(proc, "stderr", "") or "",
    )


def lifecycle_remove(
    name: str, *, runtime: str, home: Path | None = None, runner: Runner | None = None
) -> None:
    run = runner or run_cmd
    had_unit = runtime == "podman" and quadlet_unit_exists(name, home=home)
    if had_unit and quadlet_available(runtime, runner=run):
        run(["systemctl", "--user", "stop", service_name(name)], capture=True, check=True)
        run(["systemctl", "--user", "disable", service_name(name)], capture=True, check=False)
        quadlet_path(name, home=home).unlink(missing_ok=True)
        _metadata_path(name, home=home).unlink(missing_ok=True)
        run(["systemctl", "--user", "daemon-reload"], capture=True, check=True)
        _remove_runtime_container(name, runtime=runtime, run=run, allow_missing=True)
        return
    if had_unit:
        quadlet_path(name, home=home).unlink(missing_ok=True)
        _metadata_path(name, home=home).unlink(missing_ok=True)
        _remove_runtime_container(name, runtime=runtime, run=run, allow_missing=True)
        return
    _remove_runtime_container(name, runtime=runtime, run=run, allow_missing=False)


def container_log_command(
    name: str,
    *,
    runtime: str,
    follow: bool = False,
    tail: int | None = None,
    timestamps: bool = False,
    home: Path | None = None,
    runner: Runner | None = None,
) -> list[str]:
    use_quadlet = (
        runtime == "podman"
        and quadlet_unit_exists(name, home=home)
        and shutil.which("journalctl") is not None
        and shutil.which("systemctl") is not None
        and quadlet_available(runtime, runner=runner)
    )
    if use_quadlet:
        cmd = ["journalctl", "--user", "-u", service_name(name), "--no-pager"]
        if timestamps:
            cmd.append("--output=json")
        if follow:
            cmd.append("--follow")
        if tail is not None:
            cmd.extend(["-n", str(tail)])
        return cmd
    cmd = [runtime, "logs"]
    if follow:
        cmd.append("--follow")
    if tail is not None:
        cmd.extend(["--tail", str(tail)])
    if timestamps:
        cmd.append("--timestamps")
    cmd.append(name)
    return cmd


def normalize_journal_logs(output: str) -> list[str]:
    """Convert journal JSON entries to the metrics `<RFC3339> <message>` format."""
    normalized: list[str] = []
    for raw in output.splitlines():
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            normalized.append(raw)
            continue
        if not isinstance(entry, dict) or entry.get("MESSAGE") is None:
            continue
        message = entry["MESSAGE"]
        if isinstance(message, list):
            message = "".join(str(part) for part in message)
        text = str(message)
        messages = text.splitlines() or [""]
        timestamp = entry.get("__REALTIME_TIMESTAMP")
        try:
            stamp = datetime.fromtimestamp(int(timestamp) / 1_000_000, UTC).isoformat()
            stamp = stamp.replace("+00:00", "Z")
        except (TypeError, ValueError, OverflowError, OSError):
            normalized.extend(messages)
            continue
        normalized.extend(f"{stamp} {line}" for line in messages)
    return normalized
