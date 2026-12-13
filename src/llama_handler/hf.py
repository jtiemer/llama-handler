"""Hugging Face CLI integration for background model downloads (`models add`)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from llama_handler.common import die, run_cmd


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
