"""Secret redaction and content-addressed YAML config snapshots."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from llama_handler.config import MasterConfig
from llama_handler.hardware import CpuInfo, HardwareProfile, cpu_info_as_dict, profile_as_dict
from llama_handler.metrics.containers import ContainerMeta
from llama_handler.metrics.records import SCHEMA_VERSION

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
