"""Dynamic host CPU governor / EPP switching tied to container lifecycle."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llama_handler.common import DEFAULT_CPU_POWER_STATE_PATH

VALID_CPU_PERFORMANCE_MODES = frozenset({"auto", "on", "off"})

_SYSFS_CPU_ROOT = Path("/sys/devices/system/cpu")
_PERMISSION_HINT = (
    "Hint: enable rootless CPU performance switching by either:\n"
    "  - Installing/enabling `power-profiles-daemon` (`powerprofilesctl`), OR\n"
    "  - Granting group write access via /etc/tmpfiles.d/99-cpufreq-render.conf:\n"
    "      z /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference 0664 root render -\n"
    "      z /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 0664 root render -\n"
    "    then running `sudo systemd-tmpfiles --create`."
)


@dataclass(frozen=True)
class CpuPowerResult:
    """Outcome of a CPU performance mode activation or restoration attempt."""

    changed: bool
    backend: str | None = None
    previous: str | None = None
    current: str | None = None
    note: str | None = None


def _default_state_path() -> Path:
    return Path(DEFAULT_CPU_POWER_STATE_PATH).expanduser().resolve()


def read_saved_cpu_power_state(state_path: Path | None = None) -> dict[str, Any] | None:
    """Return persisted saved CPU power state dict if active, else None."""
    path = state_path or _default_state_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _save_state(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sysfs_cpufreq_files(cpu_root: Path, filename: str) -> list[Path]:
    if not cpu_root.is_dir():
        return []
    return sorted(p for p in cpu_root.glob(f"cpu[0-9]*/cpufreq/{filename}") if p.is_file())


def _all_writable(paths: list[Path]) -> bool:
    return bool(paths) and all(os.access(p, os.W_OK) for p in paths)


def _read_first_token(path: Path) -> str | None:
    try:
        val = path.read_text(encoding="utf-8", errors="replace").strip()
        return val or None
    except OSError:
        return None


def _write_sysfs_all(paths: list[Path], value: str) -> bool:
    wrote_any = False
    for p in paths:
        try:
            p.write_text(f"{value}\n", encoding="utf-8")
            wrote_any = True
        except OSError:
            return False
    return wrote_any


def _sysfs_supports_value(cpu_root: Path, avail_file: str, target: str) -> bool:
    p = cpu_root / "cpu0" / "cpufreq" / avail_file
    if not p.is_file():
        return True
    try:
        tokens = p.read_text(encoding="utf-8", errors="replace").split()
        return target in tokens
    except OSError:
        return True


def _run_tool(cmd: list[str]) -> tuple[int, str]:
    try:
        res = subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=5.0)
        return res.returncode, (res.stdout or "").strip()
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def _parse_tuned_active(output: str) -> str | None:
    # Example: "Current active profile: balanced"
    for line in output.splitlines():
        if ":" in line:
            _, val = line.split(":", 1)
            cleaned = val.strip()
            if cleaned:
                return cleaned
    return None


def _detect_and_apply_performance(
    *,
    cpu_root: Path,
) -> tuple[str | None, str | None, str | None]:
    """Try supported backends to switch CPU to performance.

    Returns ``(backend, previous, applied)`` where ``previous == applied``
    indicates the system was already in performance mode (no change made).
    Returns ``(None, None, None)`` if no writable backend is available.
    """
    # 1. Direct sysfs EPP (amd-pstate-epp / intel_pstate HWP)
    epp_files = _sysfs_cpufreq_files(cpu_root, "energy_performance_preference")
    if _all_writable(epp_files) and _sysfs_supports_value(
        cpu_root, "energy_performance_available_preferences", "performance"
    ):
        prev = _read_first_token(epp_files[0])
        if prev == "performance":
            return "sysfs-epp", prev, prev
        if prev and _write_sysfs_all(epp_files, "performance"):
            return "sysfs-epp", prev, "performance"

    # 2. Direct sysfs scaling_governor
    gov_files = _sysfs_cpufreq_files(cpu_root, "scaling_governor")
    if _all_writable(gov_files) and _sysfs_supports_value(
        cpu_root, "scaling_available_governors", "performance"
    ):
        prev = _read_first_token(gov_files[0])
        if prev == "performance":
            return "sysfs-governor", prev, prev
        if prev and _write_sysfs_all(gov_files, "performance"):
            return "sysfs-governor", prev, "performance"

    # 3. Rootless D-Bus power-profiles-daemon (`powerprofilesctl`)
    ppd = shutil.which("powerprofilesctl")
    if ppd:
        rc, cur = _run_tool([ppd, "get"])
        if rc == 0 and cur:
            if cur == "performance":
                return "powerprofilesctl", cur, cur
            rc_set, _ = _run_tool([ppd, "set", "performance"])
            if rc_set == 0:
                return "powerprofilesctl", cur, "performance"

    # 4. Rootless tuned (`tuned-adm`)
    tuned = shutil.which("tuned-adm")
    if tuned:
        rc, out = _run_tool([tuned, "active"])
        cur = _parse_tuned_active(out) if rc == 0 else None
        if cur:
            if cur == "throughput-performance":
                return "tuned-adm", cur, cur
            rc_set, _ = _run_tool([tuned, "profile", "throughput-performance"])
            if rc_set == 0:
                return "tuned-adm", cur, "throughput-performance"

    return None, None, None


def _apply_backend_value(backend: str, value: str, *, cpu_root: Path) -> bool:
    if backend == "sysfs-epp":
        files = _sysfs_cpufreq_files(cpu_root, "energy_performance_preference")
        return _all_writable(files) and _write_sysfs_all(files, value)
    if backend == "sysfs-governor":
        files = _sysfs_cpufreq_files(cpu_root, "scaling_governor")
        return _all_writable(files) and _write_sysfs_all(files, value)
    if backend == "powerprofilesctl":
        ppd = shutil.which("powerprofilesctl")
        if not ppd:
            return False
        rc, _ = _run_tool([ppd, "set", value])
        return rc == 0
    if backend == "tuned-adm":
        tuned = shutil.which("tuned-adm")
        if not tuned:
            return False
        rc, _ = _run_tool([tuned, "profile", value])
        return rc == 0
    return False


def activate_cpu_performance(
    mode: str = "auto",
    *,
    state_path: Path | None = None,
    cpu_root: Path = _SYSFS_CPU_ROOT,
) -> CpuPowerResult:
    """Switch CPU governor/EPP to performance while a container runs, saving prior state.

    - ``mode="off"``: disabled no-op.
    - ``mode="auto"``: activates if a writable backend exists; silent no-op otherwise.
    - ``mode="on"``: activates and returns an actionable hint if no writable backend exists.
    - Never overwrites an already-saved prior value (prevents flapping across engine switches).
    """
    if mode == "off":
        return CpuPowerResult(changed=False)

    path = state_path or _default_state_path()
    existing = read_saved_cpu_power_state(path)
    if existing is not None:
        backend = str(existing.get("backend") or "")
        applied = str(existing.get("applied") or "performance")
        prev = str(existing.get("previous") or "")
        if backend:
            _apply_backend_value(backend, applied, cpu_root=cpu_root)
        return CpuPowerResult(changed=False, backend=backend or None, previous=prev or None, current=applied)

    backend, prev, applied = _detect_and_apply_performance(cpu_root=cpu_root)
    if backend is None:
        note = (
            f"CPU performance mode enabled (`cpu_performance_mode: on`), but no writable CPU power "
            f"backend was found.\n{_PERMISSION_HINT}"
            if mode == "on"
            else None
        )
        return CpuPowerResult(changed=False, note=note)

    if prev == applied:
        # User already had performance active manually; do not record state so `stop` won't clobber it.
        return CpuPowerResult(changed=False, backend=backend, previous=prev, current=applied)

    with contextlib.suppress(OSError):
        _save_state(
            path,
            {
                "backend": backend,
                "previous": prev,
                "applied": applied,
            },
        )
    return CpuPowerResult(changed=True, backend=backend, previous=prev, current=applied)


def restore_cpu_performance(
    *,
    other_running: bool = False,
    state_path: Path | None = None,
    cpu_root: Path = _SYSFS_CPU_ROOT,
) -> CpuPowerResult:
    """Restore the saved CPU governor/EPP once no managed container remains running."""
    if other_running:
        return CpuPowerResult(changed=False)

    path = state_path or _default_state_path()
    saved = read_saved_cpu_power_state(path)
    if saved is None:
        return CpuPowerResult(changed=False)

    backend = str(saved.get("backend") or "")
    previous = str(saved.get("previous") or "")
    applied = str(saved.get("applied") or "")

    ok = bool(backend and previous and _apply_backend_value(backend, previous, cpu_root=cpu_root))
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)
    if ok:
        return CpuPowerResult(changed=True, backend=backend, previous=applied or None, current=previous)
    return CpuPowerResult(
        changed=False,
        backend=backend or None,
        previous=applied or None,
        note=f"Could not restore CPU power setting '{previous}' via {backend}.",
    )


def report_cpu_power_result(res: CpuPowerResult, *, restoring: bool = False) -> None:
    """Print concise user-facing feedback for CPU performance mode changes or opt-in hints."""
    if res.changed and res.backend and res.current:
        if restoring:
            print(f"CPU performance mode: restored '{res.current}' (via {res.backend})")
        elif res.previous:
            print(f"CPU performance mode: '{res.previous}' -> '{res.current}' (via {res.backend})")
        else:
            print(f"CPU performance mode: set '{res.current}' (via {res.backend})")
    elif res.note:
        print(f"Note: {res.note}", file=sys.stderr)
