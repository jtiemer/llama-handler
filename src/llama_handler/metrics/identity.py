"""Exact, machine-independent model identification against the Hugging Face cache."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from llama_handler.config import _resolve_hf_snapshot

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HF_HUB_PATH_RE = re.compile(
    r"models--(?P<owner>[^/]+?)--(?P<repo>[^/]+)/snapshots/(?P<rev>[^/]+)/(?P<rel>.+)$"
)
_QUANT_RE = re.compile(
    r"(?:^|[-_.:/])("
    r"UD-(?:I?Q\d+(?:_[A-Z0-9]+)*)"
    r"|IQ\d+R(?:-[A-Z0-9]+)?"
    r"|I?Q\d+_[A-Z0-9_]+"
    r"|MXFP\d+"
    r"|FP\d+(?:_[A-Z0-9]+)?"
    r"|BF16|F16|F32|INT\d+"
    r")(?:[-_./]|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ModelIdentity:
    """Exact, machine-independent identity of a model artifact."""

    model: str | None = None
    model_uri: str | None = None
    model_repo: str | None = None
    model_revision: str | None = None
    model_file: str | None = None
    model_format: str | None = None
    model_quant: str | None = None
    model_blob_sha256: str | None = None


def _detect_model_format(filename: str | None) -> str | None:
    if not filename:
        return None
    low = filename.lower()
    if low.endswith(".gguf"):
        return "gguf"
    if low.endswith(".rad"):
        return "rad"
    if low.endswith(".safetensors"):
        return "safetensors"
    return None


def _extract_quant_tag(*candidates: str | None) -> str | None:
    for cand in candidates:
        if not cand:
            continue
        # Explicit `:QUANT` suffix on repo alias (e.g. `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`)
        if ":" in cand and not cand.startswith(("hf://", "file://")):
            suffix = cand.rsplit(":", 1)[1].strip()
            if suffix and "/" not in suffix and not suffix.lower().endswith((".gguf", ".rad")):
                return suffix
        m = _QUANT_RE.search(cand)
        if m:
            return m.group(1).upper()
    return None


def _read_hf_blob_sha256(path: Path) -> str | None:
    """Read the 64-hex SHA-256 blob digest from an HF Hub snapshot symlink in O(1)."""
    try:
        if path.is_symlink():
            target = os.readlink(path)
            blob_name = Path(target).name
            if _HEX64_RE.match(blob_name):
                return blob_name.lower()
    except OSError:
        return None
    return None


def _find_gguf_in_snapshot(snap: Path, quant_hint: str | None) -> Path | None:
    ggufs = [f for f in sorted(snap.rglob("*.gguf")) if "mmproj" not in f.name.lower()]
    if not ggufs:
        return None
    if quant_hint:
        q_low = quant_hint.lower()
        # Prefer exact directory match (e.g. UD-Q4_K_M/...) then filename match.
        for f in ggufs:
            rel_parts = [p.lower() for p in f.relative_to(snap).parts[:-1]]
            if q_low in rel_parts:
                return f
        for f in ggufs:
            if q_low in f.name.lower():
                return f
    return ggufs[0]


def resolve_model_identity(
    model_alias: str | None,
    *,
    path_hint: str | None = None,
    hf_repo_hint: str | None = None,
    hf_cache: Path | None = None,
) -> ModelIdentity:
    """Resolve logical model alias + container path / HF repo hint into canonical identity."""
    hub_dir = (hf_cache / "hub") if hf_cache is not None else None

    # 1. Container or host HF hub snapshot path (most authoritative source).
    if path_hint:
        m = _HF_HUB_PATH_RE.search(path_hint.replace("\\", "/"))
        if m:
            owner = m.group("owner")
            repo = m.group("repo")
            rev = m.group("rev")
            rel = m.group("rel").lstrip("/")
            repo_id = f"{owner}/{repo}"
            filename = Path(rel).name
            blob_sha: str | None = None
            if hub_dir is not None:
                host_file = hub_dir / f"models--{owner}--{repo}" / "snapshots" / rev / rel
                blob_sha = _read_hf_blob_sha256(host_file)
            return ModelIdentity(
                model=model_alias or repo_id,
                model_uri=f"hf://{repo_id}@{rev}/{rel}",
                model_repo=repo_id,
                model_revision=rev,
                model_file=filename,
                model_format=_detect_model_format(filename),
                model_quant=_extract_quant_tag(rel, hf_repo_hint, model_alias),
                model_blob_sha256=blob_sha,
            )

    # 2. HF repo spec (`owner/repo`, `owner/repo:QUANT`, `hf:owner/repo:file.rad`).
    repo_spec = hf_repo_hint or (model_alias if model_alias and "/" in model_alias else None)
    if repo_spec:
        cleaned = repo_spec[3:] if repo_spec.startswith("hf:") else repo_spec
        if ":" in cleaned:
            repo_part, tag_or_file = cleaned.split(":", 1)
        else:
            repo_part, tag_or_file = cleaned, None

        if "/" in repo_part and not repo_part.startswith("/"):
            snap = _resolve_hf_snapshot(hub_dir, repo_part) if hub_dir is not None else None
            if snap is not None and hub_dir is not None:
                rev = snap.name
                chosen: Path | None = None
                if tag_or_file and tag_or_file.lower().endswith((".gguf", ".rad", ".safetensors")):
                    cand = snap / tag_or_file
                    if cand.exists() or cand.is_symlink():
                        chosen = cand
                    else:
                        matches = sorted(snap.rglob(tag_or_file))
                        if matches:
                            chosen = matches[0]
                if chosen is None:
                    rads = sorted(snap.rglob("*.rad"))
                    if rads:
                        chosen = rads[0]
                if chosen is None:
                    chosen = _find_gguf_in_snapshot(snap, tag_or_file)
                if chosen is None:
                    sts = sorted(snap.rglob("*.safetensors"))
                    if sts:
                        chosen = sts[0]

                if chosen is not None:
                    rel = chosen.relative_to(snap).as_posix()
                    filename = chosen.name
                    blob_sha = _read_hf_blob_sha256(chosen)
                    return ModelIdentity(
                        model=model_alias or repo_spec,
                        model_uri=f"hf://{repo_part}@{rev}/{rel}",
                        model_repo=repo_part,
                        model_revision=rev,
                        model_file=filename,
                        model_format=_detect_model_format(filename),
                        model_quant=_extract_quant_tag(tag_or_file, rel, model_alias),
                        model_blob_sha256=blob_sha,
                    )
                return ModelIdentity(
                    model=model_alias or repo_spec,
                    model_uri=f"hf://{repo_part}@{rev}",
                    model_repo=repo_part,
                    model_revision=rev,
                    model_quant=_extract_quant_tag(tag_or_file, model_alias),
                )

            return ModelIdentity(
                model=model_alias or repo_spec,
                model_uri=f"hf://{repo_part}",
                model_repo=repo_part,
                model_quant=_extract_quant_tag(tag_or_file, model_alias),
            )

    # 3. Local non-HF file path fallback (never leak /home/<user>/ paths).
    if path_hint:
        fname = Path(path_hint).name
        return ModelIdentity(
            model=model_alias or fname,
            model_uri=f"file://{fname}",
            model_file=fname,
            model_format=_detect_model_format(fname),
            model_quant=_extract_quant_tag(fname, model_alias),
        )

    return ModelIdentity(
        model=model_alias,
        model_quant=_extract_quant_tag(model_alias),
    )
