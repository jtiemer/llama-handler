"""Log parsing, exact model identification, config snapshotting, and Parquet export for inference metrics."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from llama_handler.common import (
    DEFAULT_METRICS_DIR,
    TARGETS,
    die,
    run_cmd,
)
from llama_handler.config import MasterConfig, _resolve_hf_snapshot
from llama_handler.container import container_info, get_runtime, image_name_from_info
from llama_handler.hardware import (
    CpuInfo,
    HardwareProfile,
    cpu_info_as_dict,
    detect_cpu_info,
    detect_hardware,
    profile_as_dict,
)

SCHEMA_VERSION = "1"

# ---------------------------------------------------------------------------
# Timestamp & log-line helpers
# ---------------------------------------------------------------------------

_RFC3339_RE = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})T(?P<time>\d{2}:\d{2}:\d{2})"
    r"(?:\.(?P<frac>\d+))?(?P<tz>Z|[+-]\d{2}:\d{2})"
)
_LLAMA_UPTIME_RE = re.compile(r"^(?P<m>\d+)\.(?P<s>\d{2})\.(?P<ms>\d{3})\.(?P<us>\d{3})$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_SENSITIVE_KEY_EXACT = frozenset(
    {
        "api_key",
        "api-key",
        "apikey",
        "hf_token",
        "hf-token",
        "secret",
        "password",
        "passwd",
        "authorization",
    }
)
_SENSITIVE_ENV_RE = re.compile(r"(KEY|TOKEN|SECRET|PASS|AUTH)", re.IGNORECASE)
_SENSITIVE_CLI_FLAGS = frozenset({"--api-key", "--hf-token", "--token"})


def parse_rfc3339_utc(raw: str) -> datetime | None:
    """Parse an RFC3339 timestamp (with optional nanoseconds and offset/Z) into UTC datetime."""
    m = _RFC3339_RE.fullmatch(raw.strip())
    if not m:
        return None
    frac = (m.group("frac") or "")[:6].ljust(6, "0")
    tz = "+00:00" if m.group("tz") == "Z" else m.group("tz")
    iso = f"{m.group('date')}T{m.group('time')}.{frac}{tz}"
    try:
        return datetime.fromisoformat(iso).astimezone(timezone.utc)
    except ValueError:
        return None


def split_timestamped_line(line: str) -> tuple[datetime | None, str]:
    """Split `<rfc3339> <message>`, tolerating torn/interleaved stdout+stderr lines."""
    stripped = line.rstrip("\r\n")
    if not stripped:
        return None, ""
    head, _, rest = stripped.partition(" ")
    ts = parse_rfc3339_utc(head)
    if ts is not None:
        return ts, rest

    # Salvage torn/interleaved lines (e.g. `202026-12-13T13:53:26.310069000+01:00 ...`)
    m = _RFC3339_RE.search(stripped[:48])
    if m:
        ts = parse_rfc3339_utc(m.group(0))
        if ts is not None:
            after = stripped[m.end() :].lstrip(" ")
            return ts, after
    return None, stripped


def parse_llama_uptime_s(raw: str | None) -> float | None:
    """Decode llama.cpp's base-60 `MMMM.SS.mmm.uuu` uptime stamp (or plain float seconds)."""
    if not raw:
        return None
    text = raw.strip()
    m = _LLAMA_UPTIME_RE.match(text)
    if m:
        return (
            int(m.group("m")) * 60.0
            + int(m.group("s"))
            + int(m.group("ms")) / 1_000.0
            + int(m.group("us")) / 1_000_000.0
        )
    try:
        return float(text)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Exact model identification (canonical URI + O(1) HF blob SHA-256)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Secret redaction & content-addressed config snapshots
# ---------------------------------------------------------------------------


def _sanitize_home(text: str) -> str:
    home = str(Path.home())
    if home and home != "/":
        return text.replace(home, "~")
    return text


def redact_command(cmd: list[str] | None) -> list[str]:
    """Redact secret values from a container CreateCommand or worker argv list."""
    if not cmd:
        return []
    out: list[str] = []
    i = 0
    while i < len(cmd):
        tok = str(cmd[i])
        if tok in {"-e", "--env"} and i + 1 < len(cmd):
            env_arg = str(cmd[i + 1])
            if "=" in env_arg:
                k, _ = env_arg.split("=", 1)
                if _SENSITIVE_ENV_RE.search(k):
                    out.extend([tok, f"{k}=<REDACTED>"])
                    i += 2
                    continue
            out.extend([tok, _sanitize_home(env_arg)])
            i += 2
            continue
        if tok in _SENSITIVE_CLI_FLAGS and i + 1 < len(cmd):
            out.extend([tok, "<REDACTED>"])
            i += 2
            continue
        matched_eq = False
        for flag in _SENSITIVE_CLI_FLAGS:
            if tok.startswith(f"{flag}="):
                out.append(f"{flag}=<REDACTED>")
                matched_eq = True
                break
        if matched_eq:
            i += 1
            continue
        out.append(_sanitize_home(tok))
        i += 1
    return out


def _redact_mapping(obj: Any) -> Any:
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if ks.lower() in _SENSITIVE_KEY_EXACT:
                cleaned[ks] = "<REDACTED>"
            else:
                cleaned[ks] = _redact_mapping(v)
        return cleaned
    if isinstance(obj, list):
        return [_redact_mapping(item) for item in obj]
    if isinstance(obj, str):
        return _sanitize_home(obj)
    return obj


def _redact_config_text(text: str | None) -> str | None:
    if text is None:
        return None
    lines: list[str] = []
    for line in text.splitlines():
        if re.match(r"^\s*(?:api[-_]?key|hf[-_]?token|password|secret)\s*[:=]", line, re.IGNORECASE):
            prefix = re.split(r"[:=]", line, maxsplit=1)[0]
            sep = ":" if ":" in line else "="
            lines.append(f"{prefix}{sep} <REDACTED>")
        else:
            lines.append(_sanitize_home(line))
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def build_config_snapshot(
    *,
    meta: ContainerMeta,
    hardware: HardwareProfile,
    cpu: CpuInfo,
    master_config: MasterConfig | None = None,
    rendered_config_text: str | None = None,
    worker_args: dict[str, list[str]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a deterministic, privacy-safe config snapshot and its 12-char SHA-256 hash."""
    snapshot: dict[str, Any] = {
        "schema_version": int(SCHEMA_VERSION),
        "target": meta.target,
        "engine": meta.engine,
        "backend": meta.backend,
        "container_name": meta.container_name,
        "image": meta.image,
        "image_digest": meta.image_digest,
        "engine_version": meta.engine_version,
        "engine_revision": meta.engine_revision,
        "runtime": meta.runtime,
        "hardware": profile_as_dict(hardware),
        "cpu": cpu_info_as_dict(cpu),
        "container_create_command": redact_command(meta.create_command),
    }
    if worker_args:
        snapshot["worker_args"] = {k: redact_command(v) for k, v in sorted(worker_args.items())}
    if master_config is not None:
        snapshot["master_config"] = _redact_mapping(master_config.raw)
    if rendered_config_text is not None:
        snapshot["rendered_config_text"] = _redact_config_text(rendered_config_text)

    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    config_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return config_hash, snapshot


def save_config_snapshot(metrics_dir: Path, config_hash: str, snapshot: dict[str, Any]) -> Path:
    """Persist a content-addressed YAML config snapshot once under `<metrics_dir>/configs/`."""
    cfg_dir = metrics_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    dest = cfg_dir / f"{config_hash}.yaml"
    if not dest.is_file():
        header = (
            f"# Content-addressed llama-handler config snapshot ({config_hash})\n"
            "# Referenced by the `config_hash` column in Parquet files under ../\n"
        )
        body = yaml.safe_dump(snapshot, sort_keys=False, default_flow_style=False, allow_unicode=True)
        dest.write_text(header + body, encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# Container & image metadata extraction
# ---------------------------------------------------------------------------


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
        img_data = inspect_image_metadata(str(img_id or img_name), runtime=runtime)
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
    try:
        proc = subprocess.run(
            [rt, "logs", "--timestamps", container_name],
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
    return proc.stdout.splitlines() if proc.stdout else []


# ---------------------------------------------------------------------------
# Unified MetricRecord representation
# ---------------------------------------------------------------------------


@dataclass
class MetricRecord:
    """One consolidated request-level (or error) row across llama.cpp and Radiance."""

    record_type: str  # "request" | "error"
    request_id: str
    collected_at_utc: datetime
    started_at_utc: datetime | None = None
    stopped_at_utc: datetime | None = None
    engine_ts_start_raw: str | None = None
    engine_ts_stop_raw: str | None = None
    engine_uptime_start_s: float | None = None
    engine_uptime_stop_s: float | None = None

    # Engine & container
    engine: str = ""
    backend: str = ""
    target: str = ""
    engine_version: str | None = None
    engine_revision: str | None = None
    image: str | None = None
    image_id: str | None = None
    image_digest: str | None = None
    container_name: str = ""
    container_id: str = ""
    runtime: str = ""
    config_hash: str | None = None

    # Exact model identity
    model: str | None = None
    model_uri: str | None = None
    model_repo: str | None = None
    model_revision: str | None = None
    model_file: str | None = None
    model_format: str | None = None
    model_quant: str | None = None
    model_blob_sha256: str | None = None

    # Concurrency / overlapping requests (engine-agnostic)
    slot_id: int | None = None
    configured_parallel: int | None = None
    parallel_active: bool | None = None
    concurrent_requests_max: int | None = None
    overlapping_request_ids: str | None = None

    # Request shape & outcome
    request_kind: str | None = None
    finish_reason: str | None = None
    truncated: bool | None = None
    num_messages: int | None = None
    num_tools: int | None = None
    max_tokens_requested: int | None = None
    error_type: str | None = None
    error_message: str | None = None

    # Prompt / prefill metrics
    prompt_tokens: int | None = None
    prompt_tokens_cached: int | None = None
    prompt_cache_hit_ratio: float | None = None
    prompt_eval_ms: float | None = None
    prompt_ms_per_token: float | None = None
    prompt_tps: float | None = None

    # Decode / generation metrics + intra-request rolling variance
    eval_tokens: int | None = None
    reasoning_tokens: int | None = None
    reasoning_ratio: float | None = None
    eval_ms: float | None = None
    eval_ms_per_token: float | None = None
    eval_tps: float | None = None
    tg_3s_min: float | None = None
    tg_3s_max: float | None = None
    tg_3s_samples: int | None = None

    # End-to-end latency
    total_tokens: int | None = None
    total_ms: float | None = None
    wall_ms: float | None = None
    overhead_ms: float | None = None
    ttft_ms: float | None = None

    # Context, KV cache & cold start
    context_tokens_end: int | None = None
    n_ctx_slot: int | None = None
    context_utilization: float | None = None
    slot_select_reason: str | None = None
    slot_lcp_similarity: float | None = None
    kv_cache_keep_ratio: float | None = None
    cold_start: bool | None = None
    model_load_ms: float | None = None

    # Speculative decoding / drafting
    draft_mechanism: str | None = None
    draft_n_max: int | None = None
    draft_tokens_generated: int | None = None
    draft_tokens_accepted: int | None = None
    draft_acceptance_rate: float | None = None
    draft_mean_accepted_len: float | None = None

    # Kernel / graph stability (llama.cpp)
    graphs_reused: int | None = None
    graph_reallocs_same: int | None = None
    graph_reallocs_changed: int | None = None

    # Key runtime knobs & host hardware (no hostname)
    kv_cache_dtype: str | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    hardware_profile: str | None = None
    gpu_name: str | None = None
    gfx_target: str | None = None
    vram_mib: int | None = None
    host_ram_mib: int | None = None
    unified_memory: bool | None = None
    cpu_model: str | None = None
    cpu_cores: int | None = None
    cpu_threads: int | None = None
    cpu_governor: str | None = None
    cpu_epp: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


# ---------------------------------------------------------------------------
# llama.cpp log parser
# ---------------------------------------------------------------------------

_LLAMA_HEADER_RE = re.compile(
    r"^(?:\[(?P<worker>\d+)\]\s+)?"
    r"(?P<ets>\d+\.\d{2}\.\d{3}\.\d{3})\s+"
    r"(?P<lvl>[IWEDV])\s+"
    r"(?P<tag>\S+)\s+"
    r"(?P<func>[^:]+): ?(?P<msg>.*)$"
)
_LLAMA_SPAWN_RE = re.compile(r"spawning server instance with name=(?P<model>\S+) on port (?P<port>\d+)")
_LLAMA_LOAD_MODEL_RE = re.compile(r"loading model '(?P<model>[^']+)'")
_LLAMA_MTP_PATH_RE = re.compile(r"creating MTP draft context against the target model '(?P<path>[^']+)'")
_LLAMA_INIT_SLOTS_RE = re.compile(
    r"initializing,\s*n_slots\s*=\s*(?P<slots>\d+),\s*n_ctx_slot\s*=\s*(?P<ctx>\d+)"
)
_LLAMA_EXIT_RE = re.compile(r"instance name=(?P<model>\S+) exited with status (?P<code>-?\d+)")

_LLAMA_SLOT_BODY_RE = re.compile(r"^id\s+(?P<slot>-?\d+)\s*\|\s*task\s+(?P<task>-?\d+)\s*\|\s*(?P<body>.*)$")
_LLAMA_SELECT_LCP_RE = re.compile(
    r"selected slot by LCP similarity,\s*f_sim_best\s*=\s*(?P<sim>[0-9.]+).*?f_keep\s*=\s*(?P<keep>[0-9.]+)"
)
_LLAMA_TG_TICK_RE = re.compile(
    r"n_gen\s*=\s*(?P<ngen>\d+),\s*tg\s*=\s*(?P<tg>[0-9.]+)\s*t/s,\s*tg_3s\s*=\s*(?P<tg3s>[0-9.]+)\s*t/s"
)
_LLAMA_PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*=\s*(?P<ms>[0-9.]+)\s*ms\s*/\s*(?P<tok>\d+)\s*tokens\s*"
    r"\(\s*(?P<mspt>[0-9.]+)\s*ms per token,\s*(?P<tps>[0-9.]+)\s*tokens per second\)"
)
_LLAMA_EVAL_RE = re.compile(
    r"^eval time\s*=\s*(?P<ms>[0-9.]+)\s*ms\s*/\s*(?P<tok>\d+)\s*tokens\s*"
    r"\(\s*(?P<mspt>[0-9.]+)\s*ms per token,\s*(?P<tps>[0-9.]+)\s*tokens per second\)"
)
_LLAMA_TOTAL_RE = re.compile(r"total time\s*=\s*(?P<ms>[0-9.]+)\s*ms\s*/\s*(?P<tok>\d+)\s*tokens")
_LLAMA_GRAPHS_REUSED_RE = re.compile(r"graphs reused\s*=\s*(?P<n>\d+)")
_LLAMA_GRAPH_REALLOCS_RE = re.compile(r"graph reallocs\s*=\s*(?P<same>\d+)\s*/\s*(?P<changed>\d+)")
_LLAMA_DRAFT_ACCEPT_RE = re.compile(
    r"draft acceptance\s*=\s*(?P<rate>[0-9.]+)\s*\(\s*(?P<acc>\d+)\s*accepted\s*/\s*(?P<gen>\d+)\s*generated\)"
    r"(?:,\s*mean len\s*=\s*(?P<mlen>[0-9.]+))?"
)
_LLAMA_RELEASE_RE = re.compile(
    r"stop processing:\s*n_tokens\s*=\s*(?P<ntok>\d+),\s*truncated\s*=\s*(?P<trunc>\d+)"
)
_LLAMA_EXC_RE = re.compile(r"got exception:\s*(?P<payload>\{.*\})")


@dataclass
class _LlamaSlotSelect:
    reason: str
    similarity: float | None = None
    keep_ratio: float | None = None


@dataclass
class _LlamaWorkerState:
    worker_id: str
    restart_seq: int = 0
    model_alias: str | None = None
    hf_repo: str | None = None
    model_path_hint: str | None = None
    draft_mechanism: str | None = None
    draft_n_max: int | None = None
    configured_parallel: int | None = None
    n_ctx_slot: int | None = None
    kv_cache_dtype: str | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    raw_args: list[str] = field(default_factory=list)
    load_started_at: datetime | None = None
    pending_cold_start: bool = False
    pending_load_ms: float | None = None
    pending_select: dict[int, _LlamaSlotSelect] = field(default_factory=dict)
    active: dict[tuple[int, int], _LlamaPendingReq] = field(default_factory=dict)


@dataclass
class _LlamaPendingReq:
    worker_id: str
    restart_seq: int
    slot_id: int
    task_id: int
    started_at_utc: datetime | None
    engine_ts_start_raw: str | None
    select: _LlamaSlotSelect | None = None
    cold_start: bool = False
    model_load_ms: float | None = None
    tg_3s_values: list[float] = field(default_factory=list)
    has_timing: bool = False
    prompt_tokens: int | None = None
    prompt_eval_ms: float | None = None
    prompt_ms_per_token: float | None = None
    prompt_tps: float | None = None
    eval_tokens: int | None = None
    eval_ms: float | None = None
    eval_ms_per_token: float | None = None
    eval_tps: float | None = None
    total_tokens: int | None = None
    total_ms: float | None = None
    graphs_reused: int | None = None
    graph_reallocs_same: int | None = None
    graph_reallocs_changed: int | None = None
    draft_acceptance_rate: float | None = None
    draft_tokens_accepted: int | None = None
    draft_tokens_generated: int | None = None
    draft_mean_accepted_len: float | None = None


def _parse_argv_pairs(argv: list[str]) -> dict[str, str]:
    """Extract `--flag value` pairs from a llama-server argument list."""
    parsed: dict[str, str] = {}
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                parsed[k] = v
                i += 1
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                parsed[tok] = argv[i + 1]
                i += 2
            else:
                parsed[tok] = "true"
                i += 1
        else:
            i += 1
    return parsed


def _apply_worker_args(worker: _LlamaWorkerState, argv: list[str]) -> None:
    worker.raw_args = list(argv)
    opts = _parse_argv_pairs(argv)
    if "--alias" in opts:
        worker.model_alias = opts["--alias"]
    if "--hf-repo" in opts:
        worker.hf_repo = opts["--hf-repo"]
    if "--model" in opts:
        worker.model_path_hint = opts["--model"]
    if "--spec-type" in opts:
        worker.draft_mechanism = opts["--spec-type"]
    elif "--model-draft" in opts or "--hf-repo-draft" in opts:
        worker.draft_mechanism = "draft-model"
    if "--spec-draft-n-max" in opts and opts["--spec-draft-n-max"].isdigit():
        worker.draft_n_max = int(opts["--spec-draft-n-max"])
    elif "--draft-max" in opts and opts["--draft-max"].isdigit():
        worker.draft_n_max = int(opts["--draft-max"])
    if "--parallel" in opts and opts["--parallel"].isdigit():
        worker.configured_parallel = int(opts["--parallel"])
    if "--batch-size" in opts and opts["--batch-size"].isdigit():
        worker.batch_size = int(opts["--batch-size"])
    if "--ubatch-size" in opts and opts["--ubatch-size"].isdigit():
        worker.ubatch_size = int(opts["--ubatch-size"])
    ck = opts.get("--cache-type-k")
    cv = opts.get("--cache-type-v")
    if ck and cv:
        worker.kv_cache_dtype = ck if ck == cv else f"{ck}/{cv}"
    elif ck or cv:
        worker.kv_cache_dtype = ck or cv


def parse_llama_logs(
    lines: list[str],
    *,
    meta: ContainerMeta,
    collected_at_utc: datetime,
    hardware: HardwareProfile,
    cpu: CpuInfo,
    hf_cache: Path | None = None,
) -> tuple[list[MetricRecord], dict[str, list[str]]]:
    """Parse llama.cpp router or single-server logs into consolidated MetricRecords.

    Returns `(records, collected_worker_args_by_model)`.
    """
    records: list[MetricRecord] = []
    workers: dict[str, _LlamaWorkerState] = {}
    worker_args_by_model: dict[str, list[str]] = {}
    identity_cache: dict[tuple[str | None, str | None, str | None], ModelIdentity] = {}

    restart_seq = 0
    spawning_worker_id: str | None = None
    collecting_args_for: str | None = None
    collected_argv: list[str] = []
    error_seq = 0

    def _get_identity(w: _LlamaWorkerState | None) -> ModelIdentity:
        if w is None:
            return ModelIdentity()
        key = (w.model_alias, w.model_path_hint, w.hf_repo)
        if key not in identity_cache:
            identity_cache[key] = resolve_model_identity(
                w.model_alias,
                path_hint=w.model_path_hint,
                hf_repo_hint=w.hf_repo,
                hf_cache=hf_cache,
            )
        return identity_cache[key]

    def _flush_spawn_args() -> None:
        nonlocal collecting_args_for, collected_argv
        if collecting_args_for is not None and collected_argv:
            w = workers.get(collecting_args_for)
            if w is not None:
                _apply_worker_args(w, collected_argv)
                label = w.model_alias or w.hf_repo or f"worker-{w.worker_id}"
                worker_args_by_model[label] = list(collected_argv)
        collecting_args_for = None
        collected_argv = []

    def _base_record(
        *,
        record_type: str,
        request_id: str,
        started_at: datetime | None,
        stopped_at: datetime | None,
        ets_start: str | None,
        ets_stop: str | None,
        w: _LlamaWorkerState | None,
    ) -> MetricRecord:
        ident = _get_identity(w)
        return MetricRecord(
            record_type=record_type,
            request_id=request_id,
            collected_at_utc=collected_at_utc,
            started_at_utc=started_at,
            stopped_at_utc=stopped_at,
            engine_ts_start_raw=ets_start,
            engine_ts_stop_raw=ets_stop,
            engine_uptime_start_s=parse_llama_uptime_s(ets_start),
            engine_uptime_stop_s=parse_llama_uptime_s(ets_stop),
            engine=meta.engine,
            backend=meta.backend,
            target=meta.target,
            engine_version=meta.engine_version,
            engine_revision=meta.engine_revision,
            image=meta.image,
            image_id=meta.image_id,
            image_digest=meta.image_digest,
            container_name=meta.container_name,
            container_id=meta.container_id,
            runtime=meta.runtime,
            model=ident.model,
            model_uri=ident.model_uri,
            model_repo=ident.model_repo,
            model_revision=ident.model_revision,
            model_file=ident.model_file,
            model_format=ident.model_format,
            model_quant=ident.model_quant,
            model_blob_sha256=ident.model_blob_sha256,
            configured_parallel=w.configured_parallel if w else None,
            n_ctx_slot=w.n_ctx_slot if w else None,
            draft_mechanism=(w.draft_mechanism or "none") if w else None,
            draft_n_max=w.draft_n_max if w else None,
            kv_cache_dtype=w.kv_cache_dtype if w else None,
            batch_size=w.batch_size if w else None,
            ubatch_size=w.ubatch_size if w else None,
            hardware_profile=hardware.name,
            gpu_name=hardware.label,
            gfx_target=hardware.gfx_target,
            vram_mib=hardware.vram_mib,
            host_ram_mib=hardware.ram_mib,
            unified_memory=hardware.unified_memory,
            cpu_model=cpu.model,
            cpu_cores=cpu.cores,
            cpu_threads=cpu.threads,
            cpu_governor=cpu.governor,
            cpu_epp=cpu.epp,
        )

    for raw_line in lines:
        ts, body = split_timestamped_line(raw_line)
        if not body:
            continue

        # Handle lines without structured header (e.g. `common_speculative_init_result:` has only 1 word tag)
        # Try structured header first, then fallback for single-token `I func:` lines.
        m_hdr = _LLAMA_HEADER_RE.match(body)
        if not m_hdr:
            # Handle `I common_speculative_init_result: creating MTP draft context...`
            m_simple = re.match(
                r"^(?:\[(?P<worker>\d+)\]\s+)?(?P<ets>\d+\.\d{2}\.\d{3}\.\d{3})\s+"
                r"(?P<lvl>[IWEDV])\s+(?P<func>[^:]+):\s*(?P<msg>.*)$",
                body,
            )
            if not m_simple:
                continue
            worker_id = m_simple.group("worker") or "main"
            ets = m_simple.group("ets")
            lvl = m_simple.group("lvl")
            tag = ""
            func = m_simple.group("func").strip()
            msg = m_simple.group("msg")
        else:
            worker_id = m_hdr.group("worker") or "main"
            ets = m_hdr.group("ets")
            lvl = m_hdr.group("lvl")
            tag = m_hdr.group("tag")
            func = m_hdr.group("func").strip()
            msg = m_hdr.group("msg")

        # Collect multi-line `spawning server instance with args:` items.
        if collecting_args_for is not None:
            if worker_id == "main" and tag == "srv" and func == "load" and msg.startswith("  "):
                collected_argv.append(msg.strip())
                continue
            _flush_spawn_args()

        # Router startup resets worker map (e.g. after `podman restart`).
        if worker_id == "main" and "starting server in router mode" in msg:
            restart_seq += 1
            workers.clear()
            continue

        # Router spawning a worker instance.
        if worker_id == "main" and tag == "srv" and func == "load":
            m_sp = _LLAMA_SPAWN_RE.search(msg)
            if m_sp:
                spawning_worker_id = m_sp.group("port")
                workers[spawning_worker_id] = _LlamaWorkerState(
                    worker_id=spawning_worker_id,
                    restart_seq=restart_seq,
                    model_alias=m_sp.group("model"),
                    load_started_at=ts,
                )
                continue
            if msg.strip() == "spawning server instance with args:" and spawning_worker_id is not None:
                collecting_args_for = spawning_worker_id
                collected_argv = []
                continue

        # Router worker exit.
        if worker_id == "main" and tag == "srv" and func == "run":
            m_ex = _LLAMA_EXIT_RE.search(msg)
            if m_ex:
                code = int(m_ex.group("code"))
                if code != 0 and ts is not None:
                    error_seq += 1
                    err_id = f"err-{int(ts.timestamp() * 1_000_000)}-{error_seq}"
                    rec = _base_record(
                        record_type="error",
                        request_id=err_id,
                        started_at=ts,
                        stopped_at=ts,
                        ets_start=ets,
                        ets_stop=ets,
                        w=None,
                    )
                    rec.model = m_ex.group("model")
                    rec.finish_reason = "error"
                    rec.error_type = "worker_exit"
                    rec.error_message = msg.strip()
                    records.append(rec)
                continue

        # Ensure worker state exists for worker-scoped lines.
        w = workers.get(worker_id)
        if w is None and worker_id != "main":
            w = _LlamaWorkerState(worker_id=worker_id, restart_seq=restart_seq)
            workers[worker_id] = w

        # MTP draft model path & mechanism.
        m_mtp = _LLAMA_MTP_PATH_RE.search(msg)
        if m_mtp:
            if w is None:
                w = _LlamaWorkerState(worker_id=worker_id, restart_seq=restart_seq)
                workers[worker_id] = w
            w.model_path_hint = m_mtp.group("path")
            if not w.draft_mechanism:
                w.draft_mechanism = "draft-mtp"
            continue

        # Model load / sleep / wake lifecycle.
        if func == "load_model":
            if w is None:
                w = _LlamaWorkerState(worker_id=worker_id, restart_seq=restart_seq)
                workers[worker_id] = w
            m_lm = _LLAMA_LOAD_MODEL_RE.search(msg)
            if m_lm:
                # Preserve original preset alias if already known, else adopt loaded model name.
                loaded_name = m_lm.group("model")
                if not w.model_alias:
                    w.model_alias = loaded_name
                if not w.hf_repo and "/" in loaded_name:
                    w.hf_repo = loaded_name
                if w.load_started_at is None:
                    w.load_started_at = ts
                continue
            m_init = _LLAMA_INIT_SLOTS_RE.search(msg)
            if m_init:
                w.configured_parallel = int(m_init.group("slots"))
                w.n_ctx_slot = int(m_init.group("ctx"))
                if w.load_started_at is not None and ts is not None:
                    w.pending_load_ms = max(0.0, (ts - w.load_started_at).total_seconds() * 1000.0)
                    w.pending_cold_start = True
                    w.load_started_at = None
                continue

        if func == "server_run_i" and "model loaded" in msg and w is not None:
            if w.load_started_at is not None and ts is not None:
                w.pending_load_ms = max(0.0, (ts - w.load_started_at).total_seconds() * 1000.0)
                w.load_started_at = None
            w.pending_cold_start = True
            continue

        if func == "handle_sleep" and w is not None:
            if "exiting sleeping state" in msg:
                w.load_started_at = ts
            continue

        # Errors / exceptions (HTTP 4xx/5xx, client disconnect, server errors).
        if lvl in {"W", "E"}:
            m_exc = _LLAMA_EXC_RE.search(msg)
            if m_exc and ts is not None:
                error_seq += 1
                err_id = f"err-{int(ts.timestamp() * 1_000_000)}-{error_seq}"
                err_type = "http_exception"
                err_msg = m_exc.group("payload")
                try:
                    parsed_err = json.loads(err_msg)
                    err_obj = parsed_err.get("error") if isinstance(parsed_err, dict) else None
                    if isinstance(err_obj, dict):
                        err_type = str(err_obj.get("type") or err_obj.get("code") or err_type)
                        err_msg = str(err_obj.get("message") or err_msg)
                except json.JSONDecodeError:
                    pass
                rec = _base_record(
                    record_type="error",
                    request_id=err_id,
                    started_at=ts,
                    stopped_at=ts,
                    ets_start=ets,
                    ets_stop=ets,
                    w=w,
                )
                rec.finish_reason = "error"
                rec.error_type = err_type
                rec.error_message = err_msg
                records.append(rec)
                continue
            if lvl == "E" and ts is not None:
                error_seq += 1
                err_id = f"err-{int(ts.timestamp() * 1_000_000)}-{error_seq}"
                rec = _base_record(
                    record_type="error",
                    request_id=err_id,
                    started_at=ts,
                    stopped_at=ts,
                    ets_start=ets,
                    ets_stop=ets,
                    w=w,
                )
                rec.finish_reason = "error"
                rec.error_type = f"{tag}.{func}".strip(".") or "server_error"
                rec.error_message = msg.strip()
                records.append(rec)
                continue

        # Slot-level request lifecycle lines.
        if tag != "slot":
            continue
        m_slot = _LLAMA_SLOT_BODY_RE.match(msg)
        if not m_slot:
            continue
        if w is None:
            w = _LlamaWorkerState(worker_id=worker_id, restart_seq=restart_seq)
            workers[worker_id] = w

        slot_id = int(m_slot.group("slot"))
        task_id = int(m_slot.group("task"))
        slot_body = m_slot.group("body").strip()

        if func == "select":
            m_lcp = _LLAMA_SELECT_LCP_RE.search(slot_body)
            if m_lcp:
                w.pending_select[slot_id] = _LlamaSlotSelect(
                    reason="lcp",
                    similarity=float(m_lcp.group("sim")),
                    keep_ratio=float(m_lcp.group("keep")),
                )
            elif "selected slot by LRU" in slot_body:
                w.pending_select[slot_id] = _LlamaSlotSelect(reason="lru")
            continue

        if func == "launch_slot_" and "processing task" in slot_body:
            sel = w.pending_select.pop(slot_id, None)
            cold = w.pending_cold_start
            load_ms = w.pending_load_ms if cold else None
            w.pending_cold_start = False
            w.pending_load_ms = None
            w.active[(slot_id, task_id)] = _LlamaPendingReq(
                worker_id=w.worker_id,
                restart_seq=w.restart_seq,
                slot_id=slot_id,
                task_id=task_id,
                started_at_utc=ts,
                engine_ts_start_raw=ets,
                select=sel,
                cold_start=cold,
                model_load_ms=load_ms,
            )
            continue

        if func == "print_timing":
            req = w.active.get((slot_id, task_id))
            if req is None:
                # Request started before log truncation; create a synthetic shell so timing isn't lost.
                req = _LlamaPendingReq(
                    worker_id=w.worker_id,
                    restart_seq=w.restart_seq,
                    slot_id=slot_id,
                    task_id=task_id,
                    started_at_utc=None,
                    engine_ts_start_raw=None,
                )
                w.active[(slot_id, task_id)] = req

            m_tick = _LLAMA_TG_TICK_RE.search(slot_body)
            if m_tick:
                req.tg_3s_values.append(float(m_tick.group("tg3s")))
                continue
            m_pe = _LLAMA_PROMPT_EVAL_RE.search(slot_body)
            if m_pe:
                req.has_timing = True
                req.prompt_eval_ms = float(m_pe.group("ms"))
                req.prompt_tokens = int(m_pe.group("tok"))
                req.prompt_ms_per_token = float(m_pe.group("mspt"))
                req.prompt_tps = float(m_pe.group("tps"))
                continue
            m_ev = _LLAMA_EVAL_RE.match(slot_body)
            if m_ev:
                req.has_timing = True
                req.eval_ms = float(m_ev.group("ms"))
                req.eval_tokens = int(m_ev.group("tok"))
                req.eval_ms_per_token = float(m_ev.group("mspt"))
                req.eval_tps = float(m_ev.group("tps"))
                continue
            m_tot = _LLAMA_TOTAL_RE.search(slot_body)
            if m_tot:
                req.has_timing = True
                req.total_ms = float(m_tot.group("ms"))
                req.total_tokens = int(m_tot.group("tok"))
                continue
            m_gr = _LLAMA_GRAPHS_REUSED_RE.search(slot_body)
            if m_gr:
                req.graphs_reused = int(m_gr.group("n"))
                continue
            m_ga = _LLAMA_GRAPH_REALLOCS_RE.search(slot_body)
            if m_ga:
                req.graph_reallocs_same = int(m_ga.group("same"))
                req.graph_reallocs_changed = int(m_ga.group("changed"))
                continue
            m_da = _LLAMA_DRAFT_ACCEPT_RE.search(slot_body)
            if m_da:
                req.draft_acceptance_rate = float(m_da.group("rate"))
                req.draft_tokens_accepted = int(m_da.group("acc"))
                req.draft_tokens_generated = int(m_da.group("gen"))
                if m_da.group("mlen") is not None:
                    req.draft_mean_accepted_len = float(m_da.group("mlen"))
                continue
            continue

        if func == "release":
            m_rel = _LLAMA_RELEASE_RE.search(slot_body)
            if not m_rel:
                continue
            req = w.active.pop((slot_id, task_id), None)
            if req is None or ts is None:
                continue

            prefix = f"r{req.restart_seq}:" if req.restart_seq > 0 else ""
            req_id = f"{prefix}w{req.worker_id}:t{req.task_id}"
            truncated = int(m_rel.group("trunc")) != 0
            ctx_end = int(m_rel.group("ntok"))

            is_aborted = not req.has_timing
            rec = _base_record(
                record_type="error" if is_aborted else "request",
                request_id=req_id,
                started_at=req.started_at_utc,
                stopped_at=ts,
                ets_start=req.engine_ts_start_raw,
                ets_stop=ets,
                w=w,
            )
            rec.slot_id = req.slot_id
            rec.cold_start = req.cold_start
            rec.model_load_ms = req.model_load_ms
            rec.context_tokens_end = ctx_end
            rec.truncated = truncated
            if w.n_ctx_slot and w.n_ctx_slot > 0:
                rec.context_utilization = ctx_end / w.n_ctx_slot
            if req.select is not None:
                rec.slot_select_reason = req.select.reason
                rec.slot_lcp_similarity = req.select.similarity
                rec.kv_cache_keep_ratio = req.select.keep_ratio

            if is_aborted:
                rec.finish_reason = "aborted"
                rec.error_type = "aborted"
                rec.error_message = "slot released without print_timing (client aborted or failed)"
            else:
                rec.finish_reason = "truncated" if truncated else "stop"

            rec.prompt_tokens = req.prompt_tokens
            rec.prompt_eval_ms = req.prompt_eval_ms
            rec.prompt_ms_per_token = req.prompt_ms_per_token
            rec.prompt_tps = req.prompt_tps
            rec.eval_tokens = req.eval_tokens
            rec.eval_ms = req.eval_ms
            rec.eval_ms_per_token = req.eval_ms_per_token
            rec.eval_tps = req.eval_tps
            rec.total_tokens = req.total_tokens
            rec.total_ms = req.total_ms
            rec.ttft_ms = req.prompt_eval_ms
            if req.started_at_utc is not None:
                rec.wall_ms = max(0.0, (ts - req.started_at_utc).total_seconds() * 1000.0)
                if rec.total_ms is not None:
                    rec.overhead_ms = rec.wall_ms - rec.total_ms
            if req.tg_3s_values:
                rec.tg_3s_min = min(req.tg_3s_values)
                rec.tg_3s_max = max(req.tg_3s_values)
                rec.tg_3s_samples = len(req.tg_3s_values)

            rec.graphs_reused = req.graphs_reused
            rec.graph_reallocs_same = req.graph_reallocs_same
            rec.graph_reallocs_changed = req.graph_reallocs_changed
            rec.draft_acceptance_rate = req.draft_acceptance_rate
            rec.draft_tokens_accepted = req.draft_tokens_accepted
            rec.draft_tokens_generated = req.draft_tokens_generated
            rec.draft_mean_accepted_len = req.draft_mean_accepted_len
            records.append(rec)

    _flush_spawn_args()
    return records, worker_args_by_model


# ---------------------------------------------------------------------------
# Radiance log parser
# ---------------------------------------------------------------------------

_RAD_LINE_RE = re.compile(r"^(?P<lvl>[IWED])\s+(?P<msg>.+)$")
_RAD_LOADING_RE = re.compile(r"^model\s+(?P<model>\S+):\s+loading\b")
_RAD_LOADED_RE = re.compile(r"^model\s+(?P<model>\S+):\s+loaded\b.*?\bin\s+(?P<secs>[0-9.]+)\s*s\b")
_RAD_SPEC_DRAFT_RE = re.compile(
    r"^speculation:\s*'(?P<mech>[^']+)'\s+(?:drafts|proposes a tree of)\s+(?P<n>\d+)"
)
_RAD_SPEC_NGRAM_RE = re.compile(r"^speculation:\s*prompt lookup only(?:\s*\(--spec-ngram\s+(?P<n>\d+)\))?")
_RAD_SPEC_OFF_RE = re.compile(r"^speculation:\s*off\b")
_RAD_KV_CACHE_RE = re.compile(r"^kv cache\s+.*?\bat\s+(?P<ctx>\d+)\b")
_RAD_MAX_IN_FLIGHT_RE = re.compile(r"^max-in-flight\s+(?P<n>\d+)")

_RAD_REQ_START_RE = re.compile(
    r"^req\s+(?P<req_id>\S+)\s+(?P<kind>\S+).*?\bmodel=(?P<model>\S+)"
    r"(?:\s+msgs=(?P<msgs>\d+)\s+tools=(?P<tools>\d+)|\s+prompts=(?P<prompts>\d+))?"
    r"\s+prompt=(?P<prompt>\d+)\s+tok\s+n=\d+\s+max_tokens=(?P<max_tok>-?\d+)"
)
_RAD_REQ_DONE_RE = re.compile(
    r"^req\s+(?P<req_id>\S+)\s+done\b.*?"
    r"\bfinish=(?P<finish>\S+)\s+"
    r"prompt=(?P<prompt>\d+)\s+\(cache\s+(?P<cache>\d+)\)\s+"
    r"gen=(?P<gen>\d+)"
    r"(?:\s+reason=(?P<reason>\d+))?\s+"
    r"ttft=(?P<ttft>-|[0-9.]+s)"
    r"(?:\s+(?P<tps>[0-9.]+)\s+tok/s)?"
    r"\s+(?P<dur>[0-9.]+)s\s*$"
)


@dataclass
class _RadModelState:
    model_id: str
    path_hint: str | None = None
    draft_mechanism: str | None = None
    draft_n_max: int | None = None
    n_ctx_slot: int | None = None
    configured_parallel: int | None = None
    kv_cache_dtype: str | None = None
    batch_size: int | None = None
    pending_cold_start: bool = False
    pending_load_ms: float | None = None


@dataclass
class _RadPendingReq:
    req_id: str
    model_id: str
    kind: str
    started_at_utc: datetime | None
    num_messages: int | None = None
    num_tools: int | None = None
    max_tokens_requested: int | None = None
    cold_start: bool = False
    model_load_ms: float | None = None


def _seed_radiance_models(
    radiance_doc: dict[str, Any] | None,
    master_config: MasterConfig | None,
) -> dict[str, _RadModelState]:
    seeded: dict[str, _RadModelState] = {}
    default_kv: str | None = None
    if isinstance(radiance_doc, dict):
        defaults = radiance_doc.get("defaults") or {}
        if isinstance(defaults, dict) and defaults.get("kv-cache-dtype"):
            default_kv = str(defaults["kv-cache-dtype"])
        models = radiance_doc.get("models") or {}
        if isinstance(models, dict):
            for mid, mcfg in models.items():
                if not isinstance(mcfg, dict):
                    continue
                st = _RadModelState(model_id=str(mid))
                if mcfg.get("model"):
                    st.path_hint = str(mcfg["model"])
                if mcfg.get("kv-cache-dtype") or default_kv:
                    st.kv_cache_dtype = str(mcfg.get("kv-cache-dtype") or default_kv)
                if isinstance(mcfg.get("max-model-len"), int):
                    st.n_ctx_slot = mcfg["max-model-len"]
                if isinstance(mcfg.get("max-num-seqs"), int):
                    st.configured_parallel = mcfg["max-num-seqs"]
                if isinstance(mcfg.get("num-speculative-tokens"), int):
                    st.draft_n_max = mcfg["num-speculative-tokens"]
                if isinstance(mcfg.get("max-num-batched-tokens"), int):
                    st.batch_size = mcfg["max-num-batched-tokens"]
                seeded[str(mid)] = st
    elif master_config is not None:
        rad_sec = master_config.raw.get("radiance") or {}
        defaults = rad_sec.get("defaults") if isinstance(rad_sec, dict) else {}
        if isinstance(defaults, dict) and defaults.get("kv-cache-dtype"):
            default_kv = str(defaults["kv-cache-dtype"])
        models = master_config.raw.get("models") or {}
        if isinstance(models, dict):
            for key, entry in models.items():
                if not isinstance(entry, dict):
                    continue
                rblock = entry.get("radiance")
                if not isinstance(rblock, dict):
                    continue
                mid = str(rblock.get("id") or key)
                st = _RadModelState(model_id=mid)
                if rblock.get("model"):
                    st.path_hint = str(rblock["model"])
                if rblock.get("kv-cache-dtype") or default_kv:
                    st.kv_cache_dtype = str(rblock.get("kv-cache-dtype") or default_kv)
                if isinstance(rblock.get("max-model-len"), int):
                    st.n_ctx_slot = rblock["max-model-len"]
                if isinstance(rblock.get("num-speculative-tokens"), int):
                    st.draft_n_max = rblock["num-speculative-tokens"]
                seeded[mid] = st
    return seeded


def parse_radiance_logs(
    lines: list[str],
    *,
    meta: ContainerMeta,
    collected_at_utc: datetime,
    hardware: HardwareProfile,
    cpu: CpuInfo,
    hf_cache: Path | None = None,
    radiance_doc: dict[str, Any] | None = None,
    master_config: MasterConfig | None = None,
) -> list[MetricRecord]:
    """Parse Radiance container logs into consolidated MetricRecords."""
    records: list[MetricRecord] = []
    models = _seed_radiance_models(radiance_doc, master_config)
    active: dict[str, _RadPendingReq] = {}
    identity_cache: dict[str, ModelIdentity] = {}
    current_loading_model: str | None = None
    error_seq = 0

    def _get_model_state(mid: str) -> _RadModelState:
        st = models.get(mid)
        if st is None:
            st = _RadModelState(model_id=mid)
            models[mid] = st
        return st

    def _get_identity(mid: str | None) -> ModelIdentity:
        if not mid:
            return ModelIdentity()
        if mid not in identity_cache:
            st = models.get(mid)
            hint = st.path_hint if st else None
            hf_hint = hint if (hint and hint.startswith("hf:")) else None
            path_hint = None if hf_hint else hint
            identity_cache[mid] = resolve_model_identity(
                mid,
                path_hint=path_hint,
                hf_repo_hint=hf_hint,
                hf_cache=hf_cache,
            )
        return identity_cache[mid]

    def _base_record(
        *,
        record_type: str,
        request_id: str,
        started_at: datetime | None,
        stopped_at: datetime | None,
        mid: str | None,
    ) -> MetricRecord:
        st = models.get(mid) if mid else None
        ident = _get_identity(mid)
        return MetricRecord(
            record_type=record_type,
            request_id=request_id,
            collected_at_utc=collected_at_utc,
            started_at_utc=started_at,
            stopped_at_utc=stopped_at,
            engine=meta.engine,
            backend=meta.backend,
            target=meta.target,
            engine_version=meta.engine_version,
            engine_revision=meta.engine_revision,
            image=meta.image,
            image_id=meta.image_id,
            image_digest=meta.image_digest,
            container_name=meta.container_name,
            container_id=meta.container_id,
            runtime=meta.runtime,
            model=ident.model or mid,
            model_uri=ident.model_uri,
            model_repo=ident.model_repo,
            model_revision=ident.model_revision,
            model_file=ident.model_file,
            model_format=ident.model_format,
            model_quant=ident.model_quant,
            model_blob_sha256=ident.model_blob_sha256,
            configured_parallel=st.configured_parallel if st else None,
            n_ctx_slot=st.n_ctx_slot if st else None,
            draft_mechanism=st.draft_mechanism if st else None,
            draft_n_max=st.draft_n_max if st else None,
            kv_cache_dtype=st.kv_cache_dtype if st else None,
            batch_size=st.batch_size if st else None,
            hardware_profile=hardware.name,
            gpu_name=hardware.label,
            gfx_target=hardware.gfx_target,
            vram_mib=hardware.vram_mib,
            host_ram_mib=hardware.ram_mib,
            unified_memory=hardware.unified_memory,
            cpu_model=cpu.model,
            cpu_cores=cpu.cores,
            cpu_threads=cpu.threads,
            cpu_governor=cpu.governor,
            cpu_epp=cpu.epp,
        )

    for raw_line in lines:
        ts, body = split_timestamped_line(raw_line)
        if not body:
            continue
        m_line = _RAD_LINE_RE.match(body)
        if not m_line:
            continue
        lvl = m_line.group("lvl")
        msg = m_line.group("msg").strip()

        if lvl == "E" and ts is not None:
            error_seq += 1
            err_id = f"err-{int(ts.timestamp() * 1_000_000)}-{error_seq}"
            rec = _base_record(
                record_type="error",
                request_id=err_id,
                started_at=ts,
                stopped_at=ts,
                mid=current_loading_model,
            )
            rec.finish_reason = "error"
            rec.error_type = "radiance_error"
            rec.error_message = msg
            records.append(rec)
            continue

        m_load = _RAD_LOADING_RE.match(msg)
        if m_load:
            current_loading_model = m_load.group("model")
            _get_model_state(current_loading_model)
            continue

        m_loaded = _RAD_LOADED_RE.match(msg)
        if m_loaded:
            mid = m_loaded.group("model")
            st = _get_model_state(mid)
            st.pending_load_ms = float(m_loaded.group("secs")) * 1000.0
            st.pending_cold_start = True
            current_loading_model = mid
            continue

        if current_loading_model is not None:
            st = _get_model_state(current_loading_model)
            m_spec = _RAD_SPEC_DRAFT_RE.match(msg)
            if m_spec:
                st.draft_mechanism = m_spec.group("mech").lower()
                st.draft_n_max = int(m_spec.group("n"))
                continue
            m_ng = _RAD_SPEC_NGRAM_RE.match(msg)
            if m_ng:
                st.draft_mechanism = "ngram"
                if m_ng.group("n"):
                    st.draft_n_max = int(m_ng.group("n"))
                continue
            if _RAD_SPEC_OFF_RE.match(msg):
                st.draft_mechanism = "none"
                st.draft_n_max = 0
                continue
            m_kv = _RAD_KV_CACHE_RE.match(msg)
            if m_kv:
                st.n_ctx_slot = int(m_kv.group("ctx"))
                continue
            m_mif = _RAD_MAX_IN_FLIGHT_RE.match(msg)
            if m_mif:
                st.configured_parallel = int(m_mif.group("n"))
                continue

        m_start = _RAD_REQ_START_RE.match(msg)
        if m_start:
            req_id = m_start.group("req_id")
            mid = m_start.group("model")
            st = _get_model_state(mid)
            cold = st.pending_cold_start
            load_ms = st.pending_load_ms if cold else None
            st.pending_cold_start = False
            st.pending_load_ms = None
            raw_max = int(m_start.group("max_tok"))
            active[req_id] = _RadPendingReq(
                req_id=req_id,
                model_id=mid,
                kind=m_start.group("kind"),
                started_at_utc=ts,
                num_messages=int(m_start.group("msgs")) if m_start.group("msgs") else None,
                num_tools=int(m_start.group("tools")) if m_start.group("tools") else None,
                max_tokens_requested=raw_max if raw_max >= 0 else None,
                cold_start=cold,
                model_load_ms=load_ms,
            )
            continue

        m_done = _RAD_REQ_DONE_RE.match(msg)
        if m_done and ts is not None:
            req_id = m_done.group("req_id")
            pending = active.pop(req_id, None)
            mid = pending.model_id if pending else current_loading_model
            finish = m_done.group("finish")
            prompt_tok = int(m_done.group("prompt"))
            cache_tok = int(m_done.group("cache"))
            gen_tok = int(m_done.group("gen"))
            reason_tok = int(m_done.group("reason")) if m_done.group("reason") is not None else None
            ttft_raw = m_done.group("ttft")
            ttft_ms = float(ttft_raw[:-1]) * 1000.0 if ttft_raw != "-" else None
            eval_tps = float(m_done.group("tps")) if m_done.group("tps") is not None else None
            total_ms = float(m_done.group("dur")) * 1000.0

            is_err = finish in {"error", "cancelled", "aborted"}
            rec = _base_record(
                record_type="error" if is_err else "request",
                request_id=req_id,
                started_at=pending.started_at_utc if pending else None,
                stopped_at=ts,
                mid=mid,
            )
            if pending is not None:
                rec.request_kind = pending.kind
                rec.num_messages = pending.num_messages
                rec.num_tools = pending.num_tools
                rec.max_tokens_requested = pending.max_tokens_requested
                rec.cold_start = pending.cold_start
                rec.model_load_ms = pending.model_load_ms

            rec.finish_reason = finish
            rec.truncated = finish == "length"
            if is_err:
                rec.error_type = finish
                rec.error_message = msg

            rec.prompt_tokens = prompt_tok
            rec.prompt_tokens_cached = cache_tok
            if prompt_tok > 0:
                rec.prompt_cache_hit_ratio = cache_tok / prompt_tok
            rec.eval_tokens = gen_tok
            rec.reasoning_tokens = reason_tok
            if reason_tok is not None and gen_tok > 0:
                rec.reasoning_ratio = reason_tok / gen_tok
            rec.total_tokens = prompt_tok + gen_tok
            rec.ttft_ms = ttft_ms
            rec.total_ms = total_ms
            rec.eval_tps = eval_tps
            if eval_tps is not None and eval_tps > 0:
                rec.eval_ms_per_token = 1000.0 / eval_tps
            if ttft_ms is not None:
                rec.prompt_eval_ms = ttft_ms
                uncached = max(0, prompt_tok - cache_tok)
                if uncached > 0 and ttft_ms > 0:
                    rec.prompt_ms_per_token = ttft_ms / uncached
                    rec.prompt_tps = uncached / (ttft_ms / 1000.0)
                rec.eval_ms = max(0.0, total_ms - ttft_ms)
            if pending is not None and pending.started_at_utc is not None:
                rec.wall_ms = max(0.0, (ts - pending.started_at_utc).total_seconds() * 1000.0)
                rec.overhead_ms = rec.wall_ms - total_ms
            else:
                rec.wall_ms = total_ms
            rec.context_tokens_end = prompt_tok + gen_tok
            if rec.n_ctx_slot and rec.n_ctx_slot > 0:
                rec.context_utilization = rec.context_tokens_end / rec.n_ctx_slot
            records.append(rec)

    return records


# ---------------------------------------------------------------------------
# Engine-agnostic overlapping-request analysis
# ---------------------------------------------------------------------------


def compute_request_overlaps(records: list[MetricRecord]) -> None:
    """Annotate every completed request row with peak concurrency and overlapping request IDs.

    Works identically across `llama-rocm`, `llama-vulkan`, and `radiance` using
    each request's `[started_at_utc, stopped_at_utc]` UTC interval.
    """
    reqs = [
        r
        for r in records
        if r.record_type == "request" and r.started_at_utc is not None and r.stopped_at_utc is not None
    ]
    if not reqs:
        return

    # Sort by start time for fast sweep.
    reqs.sort(key=lambda r: (r.started_at_utc or datetime.min.replace(tzinfo=timezone.utc), r.request_id))

    for i, cur in enumerate(reqs):
        s_i = cur.started_at_utc
        e_i = cur.stopped_at_utc
        if s_i is None or e_i is None:
            continue

        # Sweep-line events strictly within [s_i, e_i] to compute exact peak concurrency.
        events: list[tuple[datetime, int]] = [(s_i, 1), (e_i, -1)]
        overlapped_ids: list[str] = []

        for j, other in enumerate(reqs):
            if i == j:
                continue
            s_j = other.started_at_utc
            e_j = other.stopped_at_utc
            if s_j is None or e_j is None:
                continue
            if s_j >= e_i:
                break
            if e_j <= s_i:
                continue
            overlapped_ids.append(other.request_id)
            events.append((max(s_i, s_j), 1))
            events.append((min(e_i, e_j), -1))

        # Process ends (-1) before starts (+1) at identical timestamps so back-to-back requests aren't counted as concurrent.
        events.sort(key=lambda ev: (ev[0], ev[1]))
        active_now = 0
        peak = 1
        for _, delta in events:
            active_now += delta
            if active_now > peak:
                peak = active_now

        cur.concurrent_requests_max = peak
        cur.parallel_active = peak > 1
        cur.overlapping_request_ids = ",".join(sorted(set(overlapped_ids))) if overlapped_ids else None


# ---------------------------------------------------------------------------
# PyArrow schema, incremental watermark scan & Parquet I/O
# ---------------------------------------------------------------------------


def _require_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        die(
            "pyarrow is required for `llama-handler metrics`.\n"
            "Install it via uv:\n"
            "  uv pip install 'llama-handler[metrics]'   # or: uv sync --extra metrics\n"
            "Or on Arch Linux:\n"
            "  sudo pacman -S python-pyarrow"
        )
    return pa, pq


def build_arrow_schema(pa: Any) -> Any:
    """Explicit Arrow schema so every Parquet file has identical column order & types."""
    ts_utc = pa.timestamp("us", tz="UTC")
    return pa.schema(
        [
            ("record_type", pa.string()),
            ("request_id", pa.string()),
            ("collected_at_utc", ts_utc),
            ("started_at_utc", ts_utc),
            ("stopped_at_utc", ts_utc),
            ("engine_ts_start_raw", pa.string()),
            ("engine_ts_stop_raw", pa.string()),
            ("engine_uptime_start_s", pa.float64()),
            ("engine_uptime_stop_s", pa.float64()),
            ("engine", pa.string()),
            ("backend", pa.string()),
            ("target", pa.string()),
            ("engine_version", pa.string()),
            ("engine_revision", pa.string()),
            ("image", pa.string()),
            ("image_id", pa.string()),
            ("image_digest", pa.string()),
            ("container_name", pa.string()),
            ("container_id", pa.string()),
            ("runtime", pa.string()),
            ("config_hash", pa.string()),
            ("model", pa.string()),
            ("model_uri", pa.string()),
            ("model_repo", pa.string()),
            ("model_revision", pa.string()),
            ("model_file", pa.string()),
            ("model_format", pa.string()),
            ("model_quant", pa.string()),
            ("model_blob_sha256", pa.string()),
            ("slot_id", pa.int64()),
            ("configured_parallel", pa.int64()),
            ("parallel_active", pa.bool_()),
            ("concurrent_requests_max", pa.int64()),
            ("overlapping_request_ids", pa.string()),
            ("request_kind", pa.string()),
            ("finish_reason", pa.string()),
            ("truncated", pa.bool_()),
            ("num_messages", pa.int64()),
            ("num_tools", pa.int64()),
            ("max_tokens_requested", pa.int64()),
            ("error_type", pa.string()),
            ("error_message", pa.string()),
            ("prompt_tokens", pa.int64()),
            ("prompt_tokens_cached", pa.int64()),
            ("prompt_cache_hit_ratio", pa.float64()),
            ("prompt_eval_ms", pa.float64()),
            ("prompt_ms_per_token", pa.float64()),
            ("prompt_tps", pa.float64()),
            ("eval_tokens", pa.int64()),
            ("reasoning_tokens", pa.int64()),
            ("reasoning_ratio", pa.float64()),
            ("eval_ms", pa.float64()),
            ("eval_ms_per_token", pa.float64()),
            ("eval_tps", pa.float64()),
            ("tg_3s_min", pa.float64()),
            ("tg_3s_max", pa.float64()),
            ("tg_3s_samples", pa.int64()),
            ("total_tokens", pa.int64()),
            ("total_ms", pa.float64()),
            ("wall_ms", pa.float64()),
            ("overhead_ms", pa.float64()),
            ("ttft_ms", pa.float64()),
            ("context_tokens_end", pa.int64()),
            ("n_ctx_slot", pa.int64()),
            ("context_utilization", pa.float64()),
            ("slot_select_reason", pa.string()),
            ("slot_lcp_similarity", pa.float64()),
            ("kv_cache_keep_ratio", pa.float64()),
            ("cold_start", pa.bool_()),
            ("model_load_ms", pa.float64()),
            ("draft_mechanism", pa.string()),
            ("draft_n_max", pa.int64()),
            ("draft_tokens_generated", pa.int64()),
            ("draft_tokens_accepted", pa.int64()),
            ("draft_acceptance_rate", pa.float64()),
            ("draft_mean_accepted_len", pa.float64()),
            ("graphs_reused", pa.int64()),
            ("graph_reallocs_same", pa.int64()),
            ("graph_reallocs_changed", pa.int64()),
            ("kv_cache_dtype", pa.string()),
            ("batch_size", pa.int64()),
            ("ubatch_size", pa.int64()),
            ("hardware_profile", pa.string()),
            ("gpu_name", pa.string()),
            ("gfx_target", pa.string()),
            ("vram_mib", pa.int64()),
            ("host_ram_mib", pa.int64()),
            ("unified_memory", pa.bool_()),
            ("cpu_model", pa.string()),
            ("cpu_cores", pa.int64()),
            ("cpu_threads", pa.int64()),
            ("cpu_governor", pa.string()),
            ("cpu_epp", pa.string()),
        ]
    )


def is_full_dump_file(path: Path) -> bool:
    """Return True if a Parquet filename represents a `--full` dump (excluded from incremental watermarks)."""
    return "_full_" in path.stem


def scan_existing_watermarks(metrics_dir: Path) -> tuple[dict[str, datetime], set[tuple[str, str]]]:
    """Scan existing incremental Parquet files to find per-container high-water marks.

    Explicitly ignores `--full` dump files (`*_full_*.parquet`) so full dumps
    never bias incremental pickup timestamps.
    """
    watermarks: dict[str, datetime] = {}
    seen_keys: set[tuple[str, str]] = set()
    if not metrics_dir.is_dir():
        return watermarks, seen_keys

    parquet_files = sorted(
        p for p in metrics_dir.glob("*.parquet") if p.is_file() and not is_full_dump_file(p)
    )
    if not parquet_files:
        return watermarks, seen_keys

    _, pq = _require_pyarrow()
    cols = ["container_id", "stopped_at_utc", "request_id"]
    for pf in parquet_files:
        try:
            table = pq.read_table(pf, columns=cols)
        except Exception as exc:  # noqa: BLE001 - tolerate corrupt/unrelated parquet files
            print(f"Warning: skipping unreadable parquet file {pf.name}: {exc}", file=sys.stderr)
            continue

        cids = table.column("container_id").to_pylist()
        stops = table.column("stopped_at_utc").to_pylist()
        rids = table.column("request_id").to_pylist()
        for cid, stop_dt, rid in zip(cids, stops, rids, strict=False):
            if not cid:
                continue
            cid_s = str(cid)
            if rid:
                seen_keys.add((cid_s, str(rid)))
            if isinstance(stop_dt, datetime):
                stop_utc = (
                    stop_dt.replace(tzinfo=timezone.utc)
                    if stop_dt.tzinfo is None
                    else stop_dt.astimezone(timezone.utc)
                )
                prev = watermarks.get(cid_s)
                if prev is None or stop_utc > prev:
                    watermarks[cid_s] = stop_utc

    return watermarks, seen_keys


def filter_incremental_records(
    records: list[MetricRecord],
    *,
    collected_at_utc: datetime,
    watermarks: dict[str, datetime],
    seen_keys: set[tuple[str, str]],
    full: bool = False,
) -> list[MetricRecord]:
    """Filter parsed records up to `collected_at_utc`, picking up after existing watermarks unless `full=True`."""
    kept: list[MetricRecord] = []
    for rec in records:
        ts = rec.stopped_at_utc
        if ts is None or ts > collected_at_utc:
            continue
        if not full:
            key = (rec.container_id, rec.request_id)
            if key in seen_keys:
                continue
            wm = watermarks.get(rec.container_id)
            if wm is not None and ts < wm:
                continue
        kept.append(rec)
    return kept


def make_output_filename(collected_at_utc: datetime, *, full: bool = False) -> str:
    stamp = collected_at_utc.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if full:
        return f"inference_metrics_full_{stamp}.parquet"
    return f"inference_metrics_{stamp}.parquet"


def write_metrics_parquet(
    records: list[MetricRecord],
    *,
    output_path: Path,
    config_snapshots: dict[str, dict[str, Any]],
) -> Path:
    """Write consolidated MetricRecords to a strongly typed Parquet file with embedded config metadata."""
    pa, pq = _require_pyarrow()
    schema = build_arrow_schema(pa)
    metadata = {
        b"llama_handler.schema_version": SCHEMA_VERSION.encode("utf-8"),
        b"llama_handler.config_snapshot": json.dumps(
            config_snapshots, sort_keys=True, ensure_ascii=True
        ).encode("utf-8"),
    }
    schema_with_meta = schema.with_metadata(metadata)

    rows = [r.to_dict() for r in records]
    columns: dict[str, list[Any]] = {field.name: [row.get(field.name) for row in rows] for field in schema}
    table = pa.table(columns, schema=schema_with_meta)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path, compression="zstd")
    return output_path


# ---------------------------------------------------------------------------
# High-level collection orchestrator
# ---------------------------------------------------------------------------


@dataclass
class CollectionResult:
    """Summary of a `llama-handler metrics` invocation."""

    output_path: Path | None
    total_rows: int
    request_rows: int
    error_rows: int
    per_target_counts: dict[str, int]
    config_files: list[Path]
    collected_at_utc: datetime
    full: bool


def _read_text_if_exists(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def collect_metrics(
    *,
    targets: list[str] | None = None,
    metrics_dir: Path | None = None,
    full: bool = False,
    master_config: MasterConfig | None = None,
    hf_cache: Path | None = None,
    hardware_override: str | None = None,
    now_utc: datetime | None = None,
) -> CollectionResult:
    """Collect metrics across selected (or all existing) managed containers into one Parquet file."""
    # Ensure pyarrow is installed up front before doing container I/O.
    _require_pyarrow()

    collected_at = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    out_dir = (metrics_dir or Path(DEFAULT_METRICS_DIR)).expanduser().resolve()
    rt = get_runtime()

    if master_config is not None:
        hw = master_config.hardware
        eff_hf_cache = hf_cache or master_config.hf_cache
        presets_path = master_config.presets_path
        radiance_cfg_path = master_config.radiance_config_path
    else:
        hw = detect_hardware(hardware_override)
        eff_hf_cache = hf_cache
        presets_path = (eff_hf_cache / "presets.ini") if eff_hf_cache is not None else None
        radiance_cfg_path = None

    cpu = detect_cpu_info()

    target_list = targets if targets else list(TARGETS.keys())
    watermarks, seen_keys = ({}, set()) if full else scan_existing_watermarks(out_dir)

    all_kept: list[MetricRecord] = []
    per_target_counts: dict[str, int] = {}
    config_snapshots: dict[str, dict[str, Any]] = {}
    saved_config_files: list[Path] = []

    for target in target_list:
        tcfg = TARGETS[target]
        info = container_info(tcfg["container"])
        if info is None:
            if targets:
                die(f"container '{tcfg['container']}' does not exist")
            continue

        meta = extract_container_meta(target, info, runtime=rt)
        log_lines = fetch_container_logs(meta.container_name, runtime=rt)

        rendered_text: str | None = None
        worker_args: dict[str, list[str]] = {}
        if meta.engine == "radiance":
            rendered_text = _read_text_if_exists(radiance_cfg_path)
            rad_doc: dict[str, Any] | None = None
            if rendered_text:
                try:
                    loaded = yaml.safe_load(rendered_text)
                    if isinstance(loaded, dict):
                        rad_doc = loaded
                except yaml.YAMLError:
                    rad_doc = None
            parsed = parse_radiance_logs(
                log_lines,
                meta=meta,
                collected_at_utc=collected_at,
                hardware=hw,
                cpu=cpu,
                hf_cache=eff_hf_cache,
                radiance_doc=rad_doc,
                master_config=master_config,
            )
        else:
            rendered_text = _read_text_if_exists(presets_path)
            parsed, worker_args = parse_llama_logs(
                log_lines,
                meta=meta,
                collected_at_utc=collected_at,
                hardware=hw,
                cpu=cpu,
                hf_cache=eff_hf_cache,
            )

        # Compute exact overlapping-request stats on the full parsed history BEFORE incremental slicing.
        compute_request_overlaps(parsed)

        kept = filter_incremental_records(
            parsed,
            collected_at_utc=collected_at,
            watermarks=watermarks,
            seen_keys=seen_keys,
            full=full,
        )
        per_target_counts[target] = len(kept)
        if not kept:
            continue

        cfg_hash, snapshot = build_config_snapshot(
            meta=meta,
            hardware=hw,
            cpu=cpu,
            master_config=master_config,
            rendered_config_text=rendered_text,
            worker_args=worker_args or None,
        )
        cfg_file = save_config_snapshot(out_dir, cfg_hash, snapshot)
        if cfg_file not in saved_config_files:
            saved_config_files.append(cfg_file)
        config_snapshots[cfg_hash] = snapshot

        for rec in kept:
            rec.config_hash = cfg_hash
        all_kept.extend(kept)

    if not all_kept:
        return CollectionResult(
            output_path=None,
            total_rows=0,
            request_rows=0,
            error_rows=0,
            per_target_counts=per_target_counts,
            config_files=saved_config_files,
            collected_at_utc=collected_at,
            full=full,
        )

    # Sort consolidated rows chronologically by stopped_at_utc.
    all_kept.sort(
        key=lambda r: (
            r.stopped_at_utc or datetime.min.replace(tzinfo=timezone.utc),
            r.target,
            r.request_id,
        )
    )
    output_path = out_dir / make_output_filename(collected_at, full=full)
    write_metrics_parquet(all_kept, output_path=output_path, config_snapshots=config_snapshots)

    req_count = sum(1 for r in all_kept if r.record_type == "request")
    err_count = sum(1 for r in all_kept if r.record_type == "error")
    return CollectionResult(
        output_path=output_path,
        total_rows=len(all_kept),
        request_rows=req_count,
        error_rows=err_count,
        per_target_counts=per_target_counts,
        config_files=saved_config_files,
        collected_at_utc=collected_at,
        full=full,
    )
