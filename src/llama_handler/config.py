"""Master YAML config loading, HF cache scanning, and Jinja2 config rendering."""

from __future__ import annotations

import importlib.resources
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jinja2
import yaml

from llama_handler.common import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_HF_CACHE,
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_PRESET_REL,
    DEFAULT_RADIANCE_API_KEY_ENV,
    DEFAULT_RADIANCE_CONFIG_PATH,
    DEFAULT_RADIANCE_IMAGE,
    die,
)
from llama_handler.hardware import HardwareProfile, detect_hardware

LLAMA_ENGINES = {"llama-rocm", "llama-vulkan"}
ALL_ENGINES = {"llama-rocm", "llama-vulkan", "radiance"}


@dataclass
class ScannedModel:
    """One model discovered inside the Hugging Face hub cache."""

    repo_id: str
    kind: str  # "gguf" | "rad" | "checkpoint"
    engines: list[str]
    files: list[str]  # relative paths under hf_cache/hub/
    quant_tags: list[str] = field(default_factory=list)


@dataclass
class MasterConfig:
    """Parsed and normalized master `models-config.yaml`."""

    path: Path
    raw: dict[str, Any]
    hardware: HardwareProfile
    parallel: int
    hf_cache: Path
    presets_path: Path
    radiance_config_path: Path


def _format_ini_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _load_template(name: str) -> jinja2.Template:
    env = jinja2.Environment(
        keep_trailing_newline=True,
        autoescape=False,
        trim_blocks=False,
        lstrip_blocks=False,
    )
    text = (
        importlib.resources.files("llama_handler.templates")
        .joinpath(name)
        .read_text(encoding="utf-8")
    )
    return env.from_string(text)


def bundled_data_path(filename: str) -> Path:
    """Return a concrete filesystem Path to a bundled package data file."""
    ref = importlib.resources.files("llama_handler.data").joinpath(filename)
    # Works directly for normal wheel/editable installs on Arch & uv.
    return Path(str(ref))


def load_master_config(
    config_path: str | Path | None = None,
    *,
    hf_cache_override: str | None = None,
    preset_file_override: str | None = None,
    parallel_override: int | None = None,
    hardware_override: str | None = None,
) -> MasterConfig:
    """Load and validate `~/.config/llama-handler/models-config.yaml`."""
    path = Path(config_path or DEFAULT_CONFIG_PATH).expanduser().resolve()
    if not path.is_file():
        die(
            f"master config not found: {path}\n"
            "Hint: run `llama-handler config init` to create one from the skeleton "
            "or scan your Hugging Face cache."
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        die(f"invalid YAML in {path}: {exc}")
    if not isinstance(raw, dict):
        die(f"master config {path} must be a YAML mapping at top level")

    hw_section = raw.get("hardware") or {}
    if not isinstance(hw_section, dict):
        die(f"invalid `hardware` section in {path}: expected mapping")

    profile_name = hardware_override or hw_section.get("profile") or "auto"
    try:
        hw = detect_hardware(profile_name)
    except ValueError as exc:
        die(str(exc))

    # Parallelism precedence: CLI --parallel > YAML hardware.parallel > profile default.
    yaml_parallel = hw_section.get("parallel")
    if parallel_override is not None:
        parallel = parallel_override
    elif isinstance(yaml_parallel, int) and yaml_parallel > 0:
        parallel = yaml_parallel
    else:
        parallel = hw.default_parallel

    paths_section = raw.get("paths") or {}
    hf_cache = Path(
        hf_cache_override
        or paths_section.get("hf_cache")
        or DEFAULT_HF_CACHE
    ).expanduser().resolve()

    preset_rel = preset_file_override or paths_section.get("presets_file") or DEFAULT_PRESET_REL
    presets_path = Path(preset_rel)
    if not presets_path.is_absolute():
        presets_path = hf_cache / presets_path

    rad_cfg_raw = paths_section.get("radiance_config") or DEFAULT_RADIANCE_CONFIG_PATH
    radiance_config_path = Path(rad_cfg_raw).expanduser().resolve()

    return MasterConfig(
        path=path,
        raw=raw,
        hardware=hw,
        parallel=parallel,
        hf_cache=hf_cache,
        presets_path=presets_path,
        radiance_config_path=radiance_config_path,
    )


def _is_target_newer(target: Path, source: Path) -> bool:
    """Return True if `target` already exists and has mtime >= `source` mtime."""
    if not target.is_file() or not source.is_file():
        return False
    try:
        return target.stat().st_mtime >= source.stat().st_mtime
    except OSError:
        return False


def _merge_profile_overrides(
    base_opts: dict[str, Any],
    profile_overrides: dict[str, Any] | None,
    profile_name: str,
) -> dict[str, Any]:
    """Apply `profiles.<profile_name>` overrides; value `None` deletes a key."""
    merged = dict(base_opts)
    if not isinstance(profile_overrides, dict):
        return merged
    overrides = profile_overrides.get(profile_name)
    if not isinstance(overrides, dict):
        return merged
    for k, v in overrides.items():
        if v is None:
            merged.pop(k, None)
        else:
            merged[k] = v
    return merged


def build_presets_context(cfg: MasterConfig) -> dict[str, Any]:
    """Assemble template context for `presets.ini.j2`."""
    llama_cfg = cfg.raw.get("llama") or {}
    raw_defaults = dict(llama_cfg.get("defaults") or {})
    raw_defaults = _merge_profile_overrides(
        raw_defaults, llama_cfg.get("profiles"), cfg.hardware.name
    )
    # Apply effective client parallelism as global default (model entries may override
    # unless CLI --parallel was explicitly forced — handled via cfg.parallel).
    raw_defaults["parallel"] = cfg.parallel

    global_defaults = {k: _format_ini_value(v) for k, v in raw_defaults.items() if v is not None}

    sections: list[dict[str, Any]] = []
    models = cfg.raw.get("models") or {}
    if not isinstance(models, dict):
        die(f"invalid `models` section in {cfg.path}: expected mapping")

    for model_key, entry in models.items():
        if not isinstance(entry, dict):
            continue
        engines = set(entry.get("engines") or [])
        llama_block = entry.get("llama")
        if not llama_block or not isinstance(llama_block, dict):
            continue
        if engines and not (engines & LLAMA_ENGINES):
            continue
        if entry.get("enabled", True) is False:
            continue

        section_name = str(llama_block.get("preset_name") or llama_block.get("hf-repo") or model_key)
        opts = {
            k: v
            for k, v in llama_block.items()
            if k not in {"preset_name", "profiles"} and v is not None
        }
        opts = _merge_profile_overrides(opts, llama_block.get("profiles"), cfg.hardware.name)

        # On unified-memory APUs (Strix Halo), CPU tensor overrides copy RAM to RAM
        # and hurt performance; strip unless the profile block explicitly re-set it.
        if cfg.hardware.unified_memory:
            prof_block = (llama_block.get("profiles") or {}).get(cfg.hardware.name) or {}
            if "override-tensor" not in prof_block:
                opts.pop("override-tensor", None)

        # Propagate effective parallelism unless the model explicitly pinned a
        # per-model value AND did not leave it unset/auto.
        if "parallel" not in opts or opts.get("parallel") == "auto":
            opts["parallel"] = cfg.parallel

        sections.append(
            {
                "name": section_name,
                "description": entry.get("description") or "",
                "options": {k: _format_ini_value(v) for k, v in opts.items() if v is not None},
            }
        )

    return {
        "source_config": str(cfg.path),
        "hardware_profile": cfg.hardware.name,
        "parallel": cfg.parallel,
        "global_defaults": global_defaults,
        "sections": sections,
    }


def render_presets_ini(
    cfg: MasterConfig,
    *,
    force: bool = False,
    parallel_forced: bool = False,
) -> tuple[Path, bool]:
    """Render `presets.ini` via Jinja2 into the mounted HF cache directory.

    Skips rewriting if `presets.ini` already exists and is newer than the master
    YAML (`mtime(presets.ini) >= mtime(models-config.yaml)`), unless `force` or
    an explicit `--parallel` override was passed on the CLI.

    Returns `(output_path, was_written)`.
    """
    target = cfg.presets_path
    if not force and not parallel_forced and _is_target_newer(target, cfg.path):
        return target, False

    ctx = build_presets_context(cfg)
    if parallel_forced:
        # When the user explicitly passes `--parallel N` at CLI time, apply it
        # across every section too so per-model `parallel` doesn't hide the flag.
        ctx["global_defaults"]["parallel"] = str(cfg.parallel)
        for sec in ctx["sections"]:
            sec["options"]["parallel"] = str(cfg.parallel)

    tmpl = _load_template("presets.ini.j2")
    rendered = tmpl.render(**ctx)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")
    return target, True


def resolve_hf_model_path(hf_cache: Path, relative_or_repo: str) -> str:
    """Resolve a Radiance `model` spec to a `/models/...` path inside the container.

    Supported specs in `models-config.yaml`:
      - Already starting with `/models/` -> returned unchanged.
      - `hf_hub:<relative path under hf_cache/hub>` -> `/models/<rel>`.
      - `hf:<owner/repo>:<filename>` -> resolves latest snapshot under
        `hf_cache/hub/models--<owner>--<repo>/snapshots/<rev>/<filename>`
        into `/models/models--...`.
      - `hf:<owner/repo>` -> resolves latest snapshot directory into `/models/models--...`.
      - Plain relative path -> `/models/<path>`.
    """
    if relative_or_repo.startswith("/models/"):
        return relative_or_repo
    if relative_or_repo.startswith("hf_hub:"):
        rel = relative_or_repo[len("hf_hub:"):].lstrip("/")
        return f"/models/{rel}"
    if relative_or_repo.startswith("hf:"):
        rest = relative_or_repo[len("hf:"):]
        if ":" in rest:
            repo_id, subfile = rest.split(":", 1)
        else:
            repo_id, subfile = rest, ""
        snap = _resolve_hf_snapshot(hf_cache / "hub", repo_id)
        if snap is not None:
            rel_snap = snap.relative_to(hf_cache / "hub")
            if subfile:
                candidate = snap / subfile
                if candidate.exists():
                    return f"/models/{rel_snap / subfile}"
                # Fallback: search by filename inside snapshot
                matches = list(snap.rglob(subfile))
                if matches:
                    return f"/models/{matches[0].relative_to(hf_cache / 'hub')}"
            else:
                # If the snapshot has exactly one .rad file, pick it; else dir.
                rads = sorted(snap.rglob("*.rad"))
                if len(rads) == 1:
                    return f"/models/{rads[0].relative_to(hf_cache / 'hub')}"
                return f"/models/{rel_snap}"
        # If not cached yet, pass the repo ID through (Radiance supports HF repo IDs).
        return repo_id
    return f"/models/{relative_or_repo.lstrip('/')}"


def _resolve_hf_snapshot(hub_dir: Path, repo_id: str) -> Path | None:
    folder = hub_dir / f"models--{repo_id.replace('/', '--')}"
    if not folder.is_dir():
        return None
    ref_main = folder / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        snap = folder / "snapshots" / rev
        if snap.is_dir():
            return snap
    snaps = sorted((folder / "snapshots").glob("*")) if (folder / "snapshots").is_dir() else []
    return snaps[-1] if snaps else None


def build_radiance_doc(
    cfg: MasterConfig,
    *,
    port: int = DEFAULT_PORT,
    lan: bool = False,
    api_key_env: str | None = None,
    parallel_forced: bool = False,
) -> dict[str, Any]:
    """Build the pure Radiance YAML dict (`server`, `memory`, `scheduler`, `models`, ...)."""
    rad_cfg = cfg.raw.get("radiance") or {}
    if not isinstance(rad_cfg, dict):
        die(f"invalid `radiance` section in {cfg.path}: expected mapping")

    server: dict[str, Any] = dict(rad_cfg.get("server") or {})
    # Radiance runs with --network host so loopback operator checks see the
    # real client socket; bind 127.0.0.1 by default and 0.0.0.0 only on --lan.
    server["host"] = "0.0.0.0" if lan else "127.0.0.1"
    server["port"] = int(port)

    # API key: keyless on loopback unless RADIANCE_API_KEY is explicitly set;
    # on --lan, bind api-key-env (caller enforces key presence).
    if api_key_env:
        server["api-key-env"] = api_key_env
    else:
        server.pop("api-key-env", None)
        server.pop("api-key", None)

    if cfg.hardware.radiance_kernels and "kernels" not in server:
        server["kernels"] = cfg.hardware.radiance_kernels

    memory: dict[str, Any] = dict(rad_cfg.get("memory") or {})
    memory = _merge_profile_overrides(memory, rad_cfg.get("profiles"), cfg.hardware.name)
    if "gpu-headroom-mib" not in memory and "gpu-memory-mib" not in memory:
        memory["gpu-headroom-mib"] = cfg.hardware.radiance_gpu_headroom_mib

    scheduler: dict[str, Any] = dict(rad_cfg.get("scheduler") or {})
    if "load-timeout" not in scheduler:
        scheduler["load-timeout"] = "600s"

    doc: dict[str, Any] = {"server": server}
    if "cards" in rad_cfg:
        doc["cards"] = rad_cfg["cards"]
    if memory:
        doc["memory"] = memory
    if scheduler:
        doc["scheduler"] = scheduler
    if rad_cfg.get("defaults"):
        doc["defaults"] = dict(rad_cfg["defaults"])

    models_out: dict[str, Any] = {}
    models = cfg.raw.get("models") or {}
    for model_key, entry in models.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("enabled", True) is False:
            continue
        engines = set(entry.get("engines") or [])
        rad_block = entry.get("radiance")
        if not rad_block or not isinstance(rad_block, dict):
            continue
        if engines and "radiance" not in engines:
            continue

        m_opts = {
            k: v
            for k, v in rad_block.items()
            if k not in {"id", "profiles"} and v is not None
        }
        m_opts = _merge_profile_overrides(m_opts, rad_block.get("profiles"), cfg.hardware.name)

        rad_id = str(rad_block.get("id") or model_key)

        if "model" in m_opts:
            m_opts["model"] = resolve_hf_model_path(cfg.hf_cache, str(m_opts["model"]))
        elif "pool" not in m_opts:
            # No model path and no virtual pool -> skip invalid entry
            continue

        # Apply unified-memory adjustments for Strix Halo unless overridden per profile.
        if cfg.hardware.unified_memory and "pool" not in m_opts:
            prof_block = (rad_block.get("profiles") or {}).get(cfg.hardware.name) or {}
            if "placement" not in prof_block and m_opts.get("placement") == "expert_tiered":
                m_opts["placement"] = "vram"
                m_opts.pop("host-pool-mib", None)
            if "prefix-cache-mib" not in prof_block:
                m_opts.pop("prefix-cache-mib", None)

        # Client parallelism -> max-num-seqs
        if "pool" not in m_opts:
            if parallel_forced or "max-num-seqs" not in m_opts or m_opts.get("max-num-seqs") == "auto":
                m_opts["max-num-seqs"] = cfg.parallel
            if "tp" not in m_opts:
                m_opts["tp"] = 1

        models_out[rad_id] = m_opts

    doc["models"] = models_out
    if rad_cfg.get("groups"):
        doc["groups"] = dict(rad_cfg["groups"])
    return doc


def render_radiance_yaml(
    cfg: MasterConfig,
    *,
    port: int = DEFAULT_PORT,
    lan: bool = False,
    api_key_env: str | None = None,
    force: bool = False,
    parallel_forced: bool = False,
) -> tuple[Path, bool]:
    """Render Radiance's config YAML via Jinja2.

    Always regenerates when `force`, `parallel_forced`, or runtime port/auth
    changed; otherwise respects the same mtime guard as `presets.ini`.
    """
    target = cfg.radiance_config_path
    doc = build_radiance_doc(
        cfg,
        port=port,
        lan=lan,
        api_key_env=api_key_env,
        parallel_forced=parallel_forced,
    )
    rendered_yaml = yaml.safe_dump(doc, sort_keys=False, default_flow_style=False)
    tmpl = _load_template("radiance.yaml.j2")
    full = tmpl.render(
        source_config=str(cfg.path),
        hardware_profile=cfg.hardware.name,
        parallel=cfg.parallel,
        rendered_yaml=rendered_yaml.rstrip("\n"),
    )

    # Check if we should skip write (newer mtime AND identical runtime settings)
    if not force and not parallel_forced and _is_target_newer(target, cfg.path):
        try:
            existing = target.read_text(encoding="utf-8")
            if existing == full:
                return target, False
        except OSError:
            pass

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(full, encoding="utf-8")
    return target, True


def scan_hf_cache(hf_cache: Path) -> list[ScannedModel]:
    """Scan `<hf_cache>/hub/models--*` and classify each cached model by engine."""
    hub_dir = hf_cache / "hub"
    results: list[ScannedModel] = []
    if not hub_dir.is_dir():
        return results

    for model_dir in sorted(hub_dir.glob("models--*")):
        if not model_dir.is_dir():
            continue
        raw_name = model_dir.name[len("models--"):]
        parts = raw_name.split("--", 1)
        repo_id = f"{parts[0]}/{parts[1]}" if len(parts) == 2 else raw_name

        snap = _resolve_hf_snapshot(hub_dir, repo_id)
        if snap is None:
            continue

        rad_files = sorted(snap.rglob("*.rad"))
        gguf_files = [
            f for f in sorted(snap.rglob("*.gguf"))
            if "mmproj" not in f.name.lower()
        ]
        safetensors = sorted(snap.rglob("*.safetensors"))
        has_config_json = (snap / "config.json").is_file()

        if rad_files:
            results.append(
                ScannedModel(
                    repo_id=repo_id,
                    kind="rad",
                    engines=["radiance"],
                    files=[str(f.relative_to(hub_dir)) for f in rad_files],
                )
            )
        elif gguf_files:
            # Infer quant tags from subdirectory names (e.g. UD-Q4_K_M) or filename suffix
            quants: list[str] = []
            for gf in gguf_files:
                rel_snap = gf.relative_to(snap)
                if len(rel_snap.parts) > 1:
                    q = rel_snap.parts[0]
                    if q not in quants:
                        quants.append(q)
            results.append(
                ScannedModel(
                    repo_id=repo_id,
                    kind="gguf",
                    engines=["llama-rocm", "llama-vulkan"],
                    files=[str(f.relative_to(hub_dir)) for f in gguf_files],
                    quant_tags=quants,
                )
            )
        elif safetensors and has_config_json:
            results.append(
                ScannedModel(
                    repo_id=repo_id,
                    kind="checkpoint",
                    engines=["radiance"],
                    files=[str(snap.relative_to(hub_dir))],
                )
            )
    return results


def get_radiance_image(cfg: MasterConfig | None) -> str:
    if cfg is not None:
        rad = cfg.raw.get("radiance") or {}
        if isinstance(rad, dict) and rad.get("image"):
            return str(rad["image"])
    return DEFAULT_RADIANCE_IMAGE


def get_radiance_seccomp(cfg: MasterConfig | None) -> str:
    """Return `unconfined`, `bundled`, or an explicit host seccomp JSON path."""
    env_val = os.environ.get("RADIANCE_SECCOMP")
    if env_val:
        return env_val
    if cfg is not None:
        rad = cfg.raw.get("radiance") or {}
        if isinstance(rad, dict) and rad.get("seccomp"):
            return str(rad["seccomp"])
    return "unconfined"


def resolve_seccomp_opt(setting: str) -> str:
    if setting == "unconfined":
        return "seccomp=unconfined"
    if setting == "bundled":
        return f"seccomp={bundled_data_path('seccomp-radiance.json')}"
    p = Path(setting).expanduser().resolve()
    if not p.is_file():
        die(f"seccomp profile not found: {p}")
    return f"seccomp={p}"
