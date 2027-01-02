"""Container and OCI image metadata extraction plus log fetching."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from llama_handler.common import TARGETS, die, run_cmd
from llama_handler.container import get_runtime, image_name_from_info
from llama_handler.lifecycle import container_log_command, normalize_journal_logs


@dataclass
class ContainerMeta:
    """Static container & OCI image metadata for one managed target."""

    target: str
    engine: str  # "llama" | "radiance"
    backend: str  # "rocm" | "vulkan"
    runtime: str  # "podman" | "docker"
    container_name: str
    container_id: str
    running: bool
    image: str
    image_id: str | None = None
    image_digest: str | None = None
    engine_version: str | None = None
    engine_revision: str | None = None
    create_command: list[str] = field(default_factory=list)


def inspect_image_metadata(image_ref: str, runtime: str | None = None) -> dict[str, Any]:
    """Best-effort `<runtime> image inspect` for OCI labels and RepoDigests."""
    rt = runtime or get_runtime()
    res = run_cmd([rt, "image", "inspect", image_ref], capture=True, check=False)
    if res.returncode != 0 or not res.stdout:
        return {}
    try:
        data = json.loads(res.stdout)
        return data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else {}
    except json.JSONDecodeError:
        return {}


def extract_container_meta(
    target: str,
    info: dict[str, Any],
    *,
    runtime: str,
    image_inspect_data: dict[str, Any] | None = None,
    image_inspect_fn: Callable[[str, str | None], dict[str, Any]] | None = None,
) -> ContainerMeta:
    """Extract normalized ContainerMeta from `<runtime> inspect` JSON (podman or docker)."""
    tcfg = TARGETS[target]
    cfg = info.get("Config") or {}
    labels = dict(cfg.get("Labels") or {})
    img_name = image_name_from_info(info, tcfg["image"])
    img_id = info.get("Image") or info.get("ImageID")

    img_data = image_inspect_data
    if img_data is None and (
        not labels.get("org.opencontainers.image.version") or not info.get("ImageDigest")
    ):
        inspector = image_inspect_fn or inspect_image_metadata
        img_data = inspector(str(img_id or img_name), runtime)
    img_data = img_data or {}

    img_labels = (img_data.get("Config") or {}).get("Labels") or {}
    merged_labels = {**img_labels, **labels}

    digest = info.get("ImageDigest")
    if not digest:
        repo_digests = img_data.get("RepoDigests") or []
        if isinstance(repo_digests, list) and repo_digests:
            first = str(repo_digests[0])
            digest = first.split("@", 1)[1] if "@" in first else first
    if not digest and img_data.get("Digest"):
        digest = str(img_data["Digest"])

    create_cmd = cfg.get("CreateCommand")
    cmd_list = [str(x) for x in create_cmd] if isinstance(create_cmd, list) else []

    return ContainerMeta(
        target=target,
        engine=tcfg["engine"],
        backend=tcfg["backend"],
        runtime=runtime,
        container_name=tcfg["container"],
        container_id=str(info.get("Id") or tcfg["container"]),
        running=bool((info.get("State") or {}).get("Running")),
        image=img_name,
        image_id=str(img_id) if img_id else None,
        image_digest=str(digest) if digest else None,
        engine_version=str(merged_labels["org.opencontainers.image.version"])
        if merged_labels.get("org.opencontainers.image.version")
        else None,
        engine_revision=str(merged_labels["org.opencontainers.image.revision"])
        if merged_labels.get("org.opencontainers.image.revision")
        else None,
        create_command=cmd_list,
    )


def fetch_container_logs(container_name: str, *, runtime: str | None = None) -> list[str]:
    """Fetch full container logs with RFC3339 timestamps (combining stdout + stderr in order)."""
    rt = runtime or get_runtime()
    cmd = container_log_command(container_name, runtime=rt, timestamps=True)
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except FileNotFoundError:
        die(f"required command not found: {rt}")
    if proc.returncode != 0:
        detail = (proc.stdout or "").strip()
        die(f"failed to read logs for '{container_name}': {detail or f'exit {proc.returncode}'}")
    if proc.stdout and cmd[0] == "journalctl" and "--output=json" in cmd:
        return normalize_journal_logs(proc.stdout)
    return proc.stdout.splitlines() if proc.stdout else []
