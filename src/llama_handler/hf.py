"""Hugging Face CLI integration for background model downloads and deferred config updates."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llama_handler.common import DEFAULT_PORT, die, run_cmd

_DOWNLOAD_STATE_DIR = ".llama-handler-downloads"


@dataclass(frozen=True)
class DownloadJob:
    """Metadata for a managed background Hugging Face download."""

    pid: int
    repo: str
    include: tuple[str, ...]
    revision: str | None
    log_path: Path
    state_path: Path
    status: str  # "running" | "completed" | "failed"
    started_at: str
    already_running: bool = False


def find_hf_cli() -> tuple[str, bool]:
    """Return `(executable_path, is_modern_hf)` preferring `hf` over legacy `huggingface-cli`."""
    modern = shutil.which("hf")
    if modern:
        return modern, True
    legacy = shutil.which("huggingface-cli")
    if legacy:
        return legacy, False
    die(
        'Hugging Face CLI (`hf`) not found on PATH. Install it with: `uv tool install "huggingface_hub[cli]"`'
    )


def check_hf_login(cli_path: str, is_modern: bool) -> str:
    """Verify the user is authenticated with Hugging Face; die with login hint if not."""
    cmd = [cli_path, "auth", "whoami"] if is_modern else [cli_path, "whoami"]
    res = run_cmd(cmd, capture=True, check=False)
    if res.returncode != 0:
        login_cmd = "hf auth login" if is_modern else "huggingface-cli login"
        die(f"not logged in to Hugging Face; run `{login_cmd}` first")
    return (res.stdout or "").strip()


def repo_log_slug(repo: str) -> str:
    """Turn `owner/repo` into a safe log filename slug."""
    cleaned = repo.strip().replace("/", "--")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned) or "model"


def _job_slug(repo: str, include: Sequence[str] | None, revision: str | None) -> str:
    base = repo_log_slug(repo)
    norm_inc = sorted(p for p in (include or []) if p)
    if not norm_inc and not revision:
        return base
    sig = json.dumps({"include": norm_inc, "revision": revision}, sort_keys=True)
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:8]
    return f"{base}-{digest}"


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _state_dir(hf_cache: Path) -> Path:
    return hf_cache.expanduser().resolve() / _DOWNLOAD_STATE_DIR


def _write_state_atomic(state_path: Path, data: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)


def list_active_downloads(hf_cache: Path) -> list[DownloadJob]:
    """Return currently running managed background downloads for `hf_cache`."""
    sdir = _state_dir(hf_cache)
    if not sdir.is_dir():
        return []
    active: list[DownloadJob] = []
    for sp in sorted(sdir.glob("*.json")):
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or data.get("status") != "running":
            continue
        pid = int(data.get("pid") or 0)
        if not _pid_is_alive(pid):
            # Mark orphaned/stale jobs so future runs don't mistake them for active.
            data["status"] = "stale"
            with contextlib.suppress(OSError):
                _write_state_atomic(sp, data)
            continue
        active.append(
            DownloadJob(
                pid=pid,
                repo=str(data.get("repo") or ""),
                include=tuple(str(p) for p in (data.get("include") or [])),
                revision=str(data["revision"]) if data.get("revision") else None,
                log_path=Path(str(data.get("log_path") or "")),
                state_path=sp,
                status="running",
                started_at=str(data.get("started_at") or ""),
            )
        )
    return active


def find_active_download(
    hf_cache: Path,
    repo: str,
    *,
    include: Sequence[str] | None = None,
    revision: str | None = None,
) -> DownloadJob | None:
    """Return an active DownloadJob covering `(repo, include, revision)` if one is already running."""
    norm_inc = tuple(sorted(p for p in (include or []) if p))
    for job in list_active_downloads(hf_cache):
        if job.repo != repo or job.revision != revision:
            continue
        # An active full-repo download (no include filter) or matching include set covers this request.
        if not job.include or tuple(sorted(job.include)) == norm_inc:
            return job
    return None


def start_hf_download(
    repo: str,
    hf_cache: Path,
    *,
    include: list[str] | None = None,
    revision: str | None = None,
) -> tuple[int, Path]:
    """Check `hf` presence + auth, then launch a detached background download into `hf_cache/hub`."""
    if not repo or "/" not in repo or any(ch.isspace() for ch in repo):
        die(f"invalid Hugging Face repo ID {repo!r} (expected format: <owner>/<repo>)")

    cli_path, is_modern = find_hf_cli()
    check_hf_login(cli_path, is_modern)

    cache_root = hf_cache.expanduser().resolve()
    hub_dir = cache_root / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    log_path = cache_root / f"{repo_log_slug(repo)}.download.log"

    cmd: list[str] = [cli_path, "download", repo, "--cache-dir", str(hub_dir)]
    if revision:
        cmd.extend(["--revision", revision])
    for pattern in include or []:
        cmd.extend(["--include", pattern])

    with log_path.open("ab") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return proc.pid, log_path


def start_managed_hf_download(
    repo: str,
    hf_cache: Path,
    *,
    include: Sequence[str] | None = None,
    revision: str | None = None,
    config_path: Path | None = None,
    port: int | None = None,
    lan: bool | None = None,
    api_key_env: str | None = None,
    parallel: int | None = None,
    hardware_profile: str | None = None,
    preset_file: str | None = None,
) -> DownloadJob:
    """Launch a tracked, deduplicated background `hf download` that updates configs only on success."""
    if not repo or "/" not in repo or any(ch.isspace() for ch in repo):
        die(f"invalid Hugging Face repo ID {repo!r} (expected format: <owner>/<repo>)")

    cache_root = hf_cache.expanduser().resolve()
    norm_inc = tuple(p for p in (include or []) if p)

    existing = find_active_download(cache_root, repo, include=norm_inc, revision=revision)
    if existing is not None:
        return DownloadJob(
            pid=existing.pid,
            repo=existing.repo,
            include=existing.include,
            revision=existing.revision,
            log_path=existing.log_path,
            state_path=existing.state_path,
            status=existing.status,
            started_at=existing.started_at,
            already_running=True,
        )

    cli_path, is_modern = find_hf_cli()
    check_hf_login(cli_path, is_modern)

    hub_dir = cache_root / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    slug = _job_slug(repo, norm_inc, revision)
    log_path = cache_root / f"{slug}.download.log"
    state_path = _state_dir(cache_root) / f"{slug}.json"
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    state_data: dict[str, Any] = {
        "pid": 0,
        "status": "running",
        "repo": repo,
        "include": list(norm_inc),
        "revision": revision,
        "cli_path": cli_path,
        "hf_cache": str(cache_root),
        "log_path": str(log_path),
        "started_at": started_at,
        "config_path": str(config_path.expanduser().resolve()) if config_path is not None else None,
        "port": port,
        "lan": lan,
        "api_key_env": api_key_env,
        "parallel": parallel,
        "hardware_profile": hardware_profile,
        "preset_file": preset_file,
    }
    _write_state_atomic(state_path, state_data)

    worker_cmd = [sys.executable, "-m", "llama_handler.hf", "--worker", str(state_path)]
    with log_path.open("ab") as log_fh:
        proc = subprocess.Popen(
            worker_cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    state_data["pid"] = proc.pid
    _write_state_atomic(state_path, state_data)

    return DownloadJob(
        pid=proc.pid,
        repo=repo,
        include=norm_inc,
        revision=revision,
        log_path=log_path,
        state_path=state_path,
        status="running",
        started_at=started_at,
        already_running=False,
    )


def _existing_radiance_server_opts(radiance_cfg_path: Path) -> tuple[int | None, bool | None, str | None]:
    """Read `(port, lan, api_key_env)` from an existing `radiance.yaml` to avoid clobbering settings."""
    if not radiance_cfg_path.is_file():
        return None, None, None
    try:
        import yaml

        doc = yaml.safe_load(radiance_cfg_path.read_text(encoding="utf-8")) or {}
        srv = doc.get("server") if isinstance(doc, dict) else None
        if not isinstance(srv, dict):
            return None, None, None
        port = int(srv["port"]) if srv.get("port") is not None else None
        lan = srv.get("host") == "0.0.0.0"  # noqa: S104 - reading existing config value
        api_key_env = str(srv["api-key-env"]) if srv.get("api-key-env") else None
        return port, lan, api_key_env
    except Exception:
        return None, None, None


def refresh_configs_from_state(state: dict[str, Any]) -> None:
    """Re-render `presets.ini` and `radiance.yaml` after a successful background HF download."""
    config_raw = state.get("config_path")
    if not config_raw:
        return
    cfg_path = Path(str(config_raw))
    if not cfg_path.is_file():
        return

    from llama_handler.config import load_master_config, render_presets_ini, render_radiance_yaml

    cfg = load_master_config(
        cfg_path,
        hf_cache_override=state.get("hf_cache"),
        preset_file_override=state.get("preset_file"),
        parallel_override=state.get("parallel"),
        hardware_override=state.get("hardware_profile"),
    )

    ex_port, ex_lan, ex_api_key_env = _existing_radiance_server_opts(cfg.radiance_config_path)
    eff_port = int(state["port"]) if state.get("port") is not None else (ex_port or DEFAULT_PORT)
    eff_lan = bool(state["lan"]) if state.get("lan") is not None else bool(ex_lan)
    eff_api_key_env = state.get("api_key_env") if state.get("api_key_env") is not None else ex_api_key_env

    p_path, _ = render_presets_ini(cfg, force=True)
    r_path, _ = render_radiance_yaml(
        cfg,
        port=eff_port,
        lan=eff_lan,
        api_key_env=eff_api_key_env,
        force=True,
    )
    print(f"[llama-handler] Updated configs after download: {p_path}, {r_path}", flush=True)


def run_download_worker(state_path: Path) -> int:
    """Detached background worker: run `hf download` and update generated configs only on exit 0."""
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[llama-handler] failed to read download state {state_path}: {exc}", flush=True)
        return 1

    state["pid"] = os.getpid()
    state["status"] = "running"
    _write_state_atomic(state_path, state)

    cli_path = str(state["cli_path"])
    repo = str(state["repo"])
    hub_dir = Path(str(state["hf_cache"])) / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [cli_path, "download", repo, "--cache-dir", str(hub_dir)]
    if state.get("revision"):
        cmd.extend(["--revision", str(state["revision"])])
    for pattern in state.get("include") or []:
        cmd.extend(["--include", str(pattern)])

    print(f"[llama-handler] Starting download: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    finished_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    state["returncode"] = res.returncode
    state["finished_at"] = finished_at

    if res.returncode != 0:
        state["status"] = "failed"
        _write_state_atomic(state_path, state)
        print(
            f"[llama-handler] Download failed for '{repo}' (exit {res.returncode}); "
            "generated configs were not modified.",
            flush=True,
        )
        return res.returncode

    state["status"] = "completed"
    _write_state_atomic(state_path, state)
    try:
        refresh_configs_from_state(state)
    except Exception as exc:
        print(f"[llama-handler] Download succeeded, but config refresh failed: {exc}", flush=True)
        return 0
    return 0


def _worker_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llama_handler.hf")
    parser.add_argument("--worker", required=True, help="Path to download job state JSON")
    args = parser.parse_args(argv)
    return run_download_worker(Path(args.worker))


if __name__ == "__main__":
    raise SystemExit(_worker_main())
