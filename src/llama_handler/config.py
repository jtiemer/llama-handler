"""Master YAML config loading, HF cache scanning, and Jinja2 config rendering."""

from __future__ import annotations

import contextlib
import importlib.resources
import json
import os
import re
import struct
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jinja2
import yaml

from llama_handler.common import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_HF_CACHE,
    DEFAULT_LLAMA_WEBUI_CONFIG_PATH,
    DEFAULT_PORT,
    DEFAULT_PRESET_REL,
    DEFAULT_RADIANCE_CONFIG_PATH,
    DEFAULT_RADIANCE_IMAGE,
    die,
)
from llama_handler.hardware import (
    DEFAULT_MAX_LLM_RAM_MIB,
    DEFAULT_MIN_RAM_FREE_MIB,
    DEFAULT_MIN_VRAM_FREE_MIB,
    HardwareProfile,
    MemoryReserves,
    detect_hardware,
)

LLAMA_ENGINES = {"llama-rocm", "llama-vulkan"}
ALL_ENGINES = {"llama-rocm", "llama-vulkan", "radiance"}
MEMORY_RESERVE_KEYS = ("min_vram_free_mib", "min_ram_free_mib", "max_llm_ram_mib")
_GGUF_SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_YAML12_BOOL_RE = re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$")
_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
_NON_LLM_GGUF_AUDIO_ARCHS = frozenset({"parakeet", "whisper", "kokoro", "piper", "bark", "orpheus"})
_NON_LLM_GGUF_IMAGE_ARCHS = frozenset(
    {"flux", "flux2", "sd", "sd1", "sd2", "sd3", "sdxl", "qwen_image", "wan", "ltx"}
)


class _Yaml12SafeLoader(yaml.SafeLoader):
    """YAML SafeLoader using YAML 1.2 boolean rules (only true/false, not on/off/yes/no).

    Prevents PyYAML 1.1 from coercing Radiance/llama.cpp mode strings such as
    ``draft-coupling: on`` or ``prefill-tail-snapshot: off`` into booleans
    (``true``/``false``), which Radiance rejects at startup.
    """


_Yaml12SafeLoader.yaml_implicit_resolvers = {
    ch: [(tag, pat) for tag, pat in resolvers if tag != "tag:yaml.org,2002:bool"]
    for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
for _bool_ch in ("t", "T", "f", "F"):
    _Yaml12SafeLoader.yaml_implicit_resolvers.setdefault(_bool_ch, []).append(
        ("tag:yaml.org,2002:bool", _YAML12_BOOL_RE)
    )


def load_yaml_safe(text: str) -> Any:
    """Parse YAML safely with YAML 1.2 boolean semantics (preserving unquoted ``on``/``off``)."""
    return yaml.load(text, Loader=_Yaml12SafeLoader)  # noqa: S506 - yaml.SafeLoader subclass


@dataclass
class ScannedModel:
    """One model discovered inside the Hugging Face hub cache."""

    repo_id: str
    kind: str  # "gguf" | "gguf-audio" | "gguf-image" | "rad" | "checkpoint"
    engines: list[str]
    files: list[str]  # relative paths under hf_cache/hub/
    quant_tags: list[str] = field(default_factory=list)
    architecture: str | None = None


@dataclass(frozen=True)
class MissingModel:
    """A configured model whose weights are not yet cached in `<hf_cache>/hub`."""

    model_key: str
    display_id: str
    engine: str  # "radiance" | "llama"
    engines: tuple[str, ...]
    spec: str
    repo_id: str | None
    include: tuple[str, ...] = ()
    reason: str = "not found in Hugging Face hub cache"


@dataclass(frozen=True)
class AvailableModel:
    """A configured model verified present in `<hf_cache>/hub`."""

    model_key: str
    display_id: str
    engine: str  # "radiance" | "llama"
    engines: tuple[str, ...]
    resolved_path: str


@dataclass(frozen=True)
class TargetModelCheck:
    """Cache availability summary for all enabled models belonging to one target."""

    target: str  # "radiance" | "llama-rocm" | "llama-vulkan"
    engine: str  # "radiance" | "llama"
    available: list[AvailableModel]
    missing: list[MissingModel]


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
    llama_webui_config_path: Path = field(
        default_factory=lambda: Path(DEFAULT_LLAMA_WEBUI_CONFIG_PATH).expanduser().resolve()
    )
    memory_reserves: MemoryReserves = field(default_factory=MemoryReserves)
    cpu_performance_mode: str = "auto"


def parse_cpu_performance_mode(raw: dict[str, Any]) -> str:
    """Parse `hardware.cpu_performance_mode` (`auto` | `on` | `off` or boolean)."""
    hw_sec = raw.get("hardware")
    if not isinstance(hw_sec, dict) or "cpu_performance_mode" not in hw_sec:
        return "auto"
    val = hw_sec["cpu_performance_mode"]
    if val is None:
        return "auto"
    if isinstance(val, bool):
        return "on" if val else "off"
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"auto", "on", "off"}:
            return low
        if low in {"true", "yes", "1"}:
            return "on"
        if low in {"false", "no", "0"}:
            return "off"
    die(f"invalid hardware.cpu_performance_mode: {val!r} (expected: auto, on, off, true, or false)")


def get_cpu_performance_mode(cfg: MasterConfig | None) -> str:
    """Return normalized CPU performance mode (`auto` | `on` | `off`)."""
    return cfg.cpu_performance_mode if cfg is not None else "auto"


def has_memory_reserves_configured(raw: dict[str, Any]) -> bool:
    """Return True if all 3 memory reserve keys are explicitly present under `hardware:`."""
    hw_sec = raw.get("hardware")
    if not isinstance(hw_sec, dict):
        return False
    return all(k in hw_sec for k in MEMORY_RESERVE_KEYS)


def parse_memory_reserves(raw: dict[str, Any]) -> MemoryReserves:
    """Parse desktop VRAM headroom and host RAM reserves/caps from `hardware:`."""
    hw_sec = raw.get("hardware")
    if not isinstance(hw_sec, dict):
        return MemoryReserves()

    def _parse_nonneg(key: str, default: int | None) -> int | None:
        if key not in hw_sec:
            return default
        val = hw_sec[key]
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, int | float) or val < 0:
            die(f"invalid hardware.{key}: {val!r} (expected non-negative MiB integer or null)")
        iv = int(val)
        return None if (key == "max_llm_ram_mib" and iv == 0) else iv

    min_vram = _parse_nonneg("min_vram_free_mib", DEFAULT_MIN_VRAM_FREE_MIB)
    min_ram = _parse_nonneg("min_ram_free_mib", DEFAULT_MIN_RAM_FREE_MIB)
    max_ram = _parse_nonneg("max_llm_ram_mib", DEFAULT_MAX_LLM_RAM_MIB)
    return MemoryReserves(
        min_vram_free_mib=DEFAULT_MIN_VRAM_FREE_MIB if min_vram is None else min_vram,
        min_ram_free_mib=DEFAULT_MIN_RAM_FREE_MIB if min_ram is None else min_ram,
        max_llm_ram_mib=max_ram,
    )


def _format_gib(mib: int | None) -> str:
    if mib is None or mib == 0:
        return "0"
    if mib % 1024 == 0:
        return str(mib // 1024)
    return f"{mib / 1024:.1f}"


def prompt_memory_reserves(
    hw: HardwareProfile,
    *,
    existing: MemoryReserves | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> MemoryReserves:
    """Interactively prompt for VRAM headroom and system RAM reserves/caps (in GiB)."""
    reader = input_fn if input_fn is not None else input
    defaults = existing or MemoryReserves()
    vram_note = f"{hw.vram_mib / 1024:.1f} GiB VRAM" if hw.vram_mib else "VRAM unknown"
    ram_note = f"{hw.ram_mib / 1024:.1f} GiB RAM" if hw.ram_mib else "RAM unknown"
    print(f"Memory reserve setup (detected: {hw.name}, {vram_note}, {ram_note}):", file=sys.stderr)

    def _ask_gib(
        prompt_text: str, default_mib: int | None, *, allow_zero_unlimited: bool = False
    ) -> int | None:
        default_str = _format_gib(default_mib)
        while True:
            try:
                raw = reader(f"  {prompt_text} [{default_str}]: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("", file=sys.stderr)
                return default_mib
            if not raw:
                return default_mib
            if allow_zero_unlimited and raw.lower() in {"0", "none", "unlimited"}:
                return None
            try:
                val = float(raw)
                if val < 0:
                    raise ValueError
            except ValueError:
                print("  Please enter a non-negative number in GiB (e.g. 2, 16, 32).", file=sys.stderr)
                continue
            mib = round(val * 1024)
            return None if (allow_zero_unlimited and mib == 0) else mib

    min_vram = _ask_gib(
        "Minimum VRAM to keep free on discrete GPU for desktop (GiB)",
        defaults.min_vram_free_mib,
    )
    min_ram = _ask_gib(
        "Minimum available system memory (RAM) for everything except LLMs (GiB)",
        defaults.min_ram_free_mib,
    )
    max_ram = _ask_gib(
        "Maximum system memory (RAM) to use for LLM containers (GiB, 0 = unlimited)",
        defaults.max_llm_ram_mib,
        allow_zero_unlimited=True,
    )
    return MemoryReserves(
        min_vram_free_mib=defaults.min_vram_free_mib if min_vram is None else min_vram,
        min_ram_free_mib=defaults.min_ram_free_mib if min_ram is None else min_ram,
        max_llm_ram_mib=max_ram,
    )


def save_memory_reserves_to_yaml(path: Path, reserves: MemoryReserves) -> None:
    """Persist memory reserve settings under `hardware:` in `models-config.yaml`, preserving comments."""
    values: dict[str, str] = {
        "min_vram_free_mib": str(reserves.min_vram_free_mib),
        "min_ram_free_mib": str(reserves.min_ram_free_mib),
        "max_llm_ram_mib": "null" if reserves.max_llm_ram_mib is None else str(reserves.max_llm_ram_mib),
    }
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)

    # Locate the top-level `hardware:` block.
    hw_start: int | None = None
    hw_end = len(lines)
    for i, line in enumerate(lines):
        if re.match(r"^hardware\s*:\s*(?:#.*)?$", line):
            hw_start = i
            continue
        if hw_start is not None and line and not line[0].isspace() and not line.lstrip().startswith("#"):
            hw_end = i
            break

    if hw_start is None:
        # Append a clean `hardware:` block if missing.
        suffix = "\n" if text and not text.endswith("\n") else ""
        block = (
            f"{suffix}hardware:\n"
            f"  min_vram_free_mib: {values['min_vram_free_mib']}\n"
            f"  min_ram_free_mib: {values['min_ram_free_mib']}\n"
            f"  max_llm_ram_mib: {values['max_llm_ram_mib']}\n"
        )
        path.write_text(text + block, encoding="utf-8")
        return

    updated: set[str] = set()
    new_block: list[str] = []
    for line in lines[hw_start:hw_end]:
        replaced = False
        for key, val in values.items():
            m = re.match(rf"^(\s+{re.escape(key)}\s*:\s*).*?(\s*(?:#.*)?)$", line.rstrip("\r\n"))
            if m:
                eol = "\n" if line.endswith("\n") else ""
                new_block.append(f"{m.group(1)}{val}{m.group(2)}{eol}")
                updated.add(key)
                replaced = True
                break
        if not replaced:
            new_block.append(line)

    missing = [k for k in MEMORY_RESERVE_KEYS if k not in updated]
    if missing:
        # Insert missing keys right after the last non-blank line in `hardware:`.
        insert_at = len(new_block)
        while insert_at > 1 and not new_block[insert_at - 1].strip():
            insert_at -= 1
        additions = [f"  {k}: {values[k]}\n" for k in missing]
        if new_block and insert_at > 0 and not new_block[insert_at - 1].endswith("\n"):
            new_block[insert_at - 1] += "\n"
        new_block[insert_at:insert_at] = additions

    out = "".join(lines[:hw_start] + new_block + lines[hw_end:])
    path.write_text(out, encoding="utf-8")


def _format_ini_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _load_template(name: str) -> jinja2.Template:
    env = jinja2.Environment(
        keep_trailing_newline=True,
        autoescape=False,  # noqa: S701 - renders INI/YAML config, not HTML
        trim_blocks=False,
        lstrip_blocks=False,
    )
    text = importlib.resources.files("llama_handler.templates").joinpath(name).read_text(encoding="utf-8")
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
        raw = load_yaml_safe(path.read_text(encoding="utf-8")) or {}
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
    hf_cache = (
        Path(hf_cache_override or paths_section.get("hf_cache") or DEFAULT_HF_CACHE).expanduser().resolve()
    )

    preset_rel = preset_file_override or paths_section.get("presets_file") or DEFAULT_PRESET_REL
    presets_path = Path(preset_rel)
    if not presets_path.is_absolute():
        presets_path = hf_cache / presets_path

    rad_cfg_raw = paths_section.get("radiance_config") or DEFAULT_RADIANCE_CONFIG_PATH
    radiance_config_path = Path(rad_cfg_raw).expanduser().resolve()

    webui_cfg_raw = paths_section.get("llama_webui_config") or DEFAULT_LLAMA_WEBUI_CONFIG_PATH
    llama_webui_config_path = Path(webui_cfg_raw).expanduser().resolve()

    reserves = parse_memory_reserves(raw)
    cpu_perf_mode = parse_cpu_performance_mode(raw)

    return MasterConfig(
        path=path,
        raw=raw,
        hardware=hw,
        parallel=parallel,
        hf_cache=hf_cache,
        presets_path=presets_path,
        radiance_config_path=radiance_config_path,
        llama_webui_config_path=llama_webui_config_path,
        memory_reserves=reserves,
        cpu_performance_mode=cpu_perf_mode,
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


def _atomic_write_text(target: Path, content: str, *, mode: int = 0o644) -> None:
    """Atomically write UTF-8 text to `target` via a sibling temporary file.

    Applies `mode` (default `0o644`) explicitly because `NamedTemporaryFile`
    creates files with `0o600`, which prevents non-root containers (e.g.
    Radiance running as UID 65532) from reading bind-mounted config files.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def format_models_add_command(missing: MissingModel) -> str:
    """Return an actionable `llama-handler models add ...` command string for a missing model."""
    if not missing.repo_id:
        return f"# verify local file in HF cache for '{missing.display_id}' ({missing.spec})"
    parts = ["llama-handler", "models", "add", missing.repo_id]
    for pat in missing.include:
        parts.extend(["--include", f"'{pat}'"])
    return " ".join(parts)


def _hf_file_include_patterns(subfile: str) -> tuple[str, ...]:
    cleaned = subfile.strip().lstrip("/")
    if not cleaned:
        return ()
    if "/" in cleaned:
        return (cleaned,)
    return (cleaned, f"*/{cleaned}")


def _parse_hf_repo_spec(spec: str) -> tuple[str | None, str | None]:
    """Parse `owner/repo[:selector]` or `hf:owner/repo[:selector]` into `(repo_id, selector)`."""
    cleaned = spec[len("hf:") :] if spec.startswith("hf:") else spec
    if ":" in cleaned:
        repo_id, selector = cleaned.split(":", 1)
    else:
        repo_id, selector = cleaned, None
    repo_id = repo_id.strip()
    selector = selector.strip() if selector is not None else None
    if not repo_id or "/" not in repo_id or repo_id.startswith("/") or any(c.isspace() for c in repo_id):
        return None, selector or None
    return repo_id, selector or None


def _verify_gguf_shards(chosen: Path) -> tuple[Path | None, str | None]:
    """Verify a GGUF file exists and, if multi-shard, all shards are present; return first shard."""
    if not chosen.is_file():
        return None, f"cached file missing or broken symlink: {chosen.name}"
    m = _GGUF_SHARD_RE.match(chosen.name)
    if not m:
        return chosen, None
    prefix = m.group("prefix")
    total = int(m.group("total"))
    if total <= 1:
        return chosen, None
    present = 0
    for idx in range(1, total + 1):
        shard = chosen.parent / f"{prefix}-{idx:05d}-of-{total:05d}.gguf"
        if shard.is_file():
            present += 1
    if present < total:
        return None, f"incomplete GGUF shards ({present}/{total} present)"
    first_shard = chosen.parent / f"{prefix}-00001-of-{total:05d}.gguf"
    return (first_shard if first_shard.is_file() else chosen), None


def _find_gguf_in_snapshot(snap: Path, selector: str | None) -> tuple[Path | None, str | None]:
    """Locate a cached GGUF file in `snap` matching optional filename or quant tag."""
    ggufs = [f for f in sorted(snap.rglob("*.gguf")) if "mmproj" not in f.name.lower()]
    if not ggufs:
        return None, "no GGUF files found in cached snapshot"

    candidates: list[Path] = []
    if selector:
        sel = selector.strip().lstrip("/")
        if sel.lower().endswith(".gguf"):
            direct = snap / sel
            if direct.is_file():
                candidates = [direct]
            else:
                candidates = [f for f in ggufs if f.name.lower() == Path(sel).name.lower()]
        else:
            q_low = sel.lower()
            # 1. Exact subdirectory name match (e.g. `UD-Q4_K_M/model.gguf`).
            candidates = [f for f in ggufs if q_low in [p.lower() for p in f.relative_to(snap).parts[:-1]]]
            # 2. Token-boundary filename match (avoids `Q4_K_M` matching `UD-Q4_K_M` when both exist).
            if not candidates:
                tok_re = re.compile(rf"(?:^|[-_.]){re.escape(sel)}(?:[-_.]|\.gguf$)", re.IGNORECASE)
                candidates = [f for f in ggufs if tok_re.search(f.name)]
            # 3. Substring fallback.
            if not candidates:
                candidates = [f for f in ggufs if q_low in f.name.lower()]
        if not candidates:
            return None, f"quant/file '{selector}' not found in cached snapshot"
    else:
        candidates = ggufs

    return _verify_gguf_shards(candidates[0])


def _is_truthy_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int | float):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _snapshot_dir_for_container_model_path(hf_cache: Path, container_path: str) -> Path | None:
    """Return the host snapshot directory for a resolved `/root/.cache/huggingface/hub/...` model path."""
    prefix = "/root/.cache/huggingface/hub/"
    if not container_path.startswith(prefix):
        return None
    rel = Path(container_path[len(prefix) :].lstrip("/"))
    if len(rel.parts) >= 3 and rel.parts[0].startswith("models--") and rel.parts[1] == "snapshots":
        snap = hf_cache / "hub" / rel.parts[0] / "snapshots" / rel.parts[2]
        if snap.is_dir():
            return snap
    return None


def _find_mmproj_in_snapshot(snap: Path, selector: str | None = None) -> tuple[Path | None, str | None]:
    """Locate a cached `*mmproj*.gguf` file in `snap`, optionally matching a filename/selector."""
    mmprojs = [f for f in sorted(snap.rglob("*.gguf")) if "mmproj" in f.name.lower() and f.is_file()]
    if not mmprojs:
        return None, "no mmproj GGUF file found in cached snapshot"

    if selector:
        sel = selector.strip().lstrip("/")
        direct = snap / sel
        if direct.is_file():
            return direct, None
        sel_name = Path(sel).name.lower()
        exact = [f for f in mmprojs if f.name.lower() == sel_name]
        if exact:
            return exact[0], None
        partial = [f for f in mmprojs if sel.lower() in f.name.lower()]
        if partial:
            return partial[0], None
        return None, f"mmproj '{selector}' not found in cached snapshot"

    # Prefer higher-precision projectors (bf16 > f16 > f32) when multiple exist.
    for pref in ("bf16", "f16", "f32"):
        for f in mmprojs:
            if pref in f.name.lower():
                return f, None
    return mmprojs[0], None


def _resolve_llama_mmproj_entry(
    hf_cache: Path,
    raw_spec: str,
    *,
    snap_hint: Path | None = None,
) -> tuple[str | None, str, str | None, tuple[str, ...], str]:
    """Resolve an explicit llama.cpp `mmproj` spec strictly against `<hf_cache>/hub`."""
    hub_dir = hf_cache / "hub"
    spec = raw_spec.strip()
    if not spec:
        return None, spec, None, (), "empty mmproj spec"

    if spec.startswith("hf:"):
        repo_id, subfile = _parse_hf_repo_spec(spec)
        include = _hf_file_include_patterns(subfile) if subfile else ("*mmproj*.gguf",)
        if not repo_id:
            return None, spec, None, include, f"invalid hf mmproj spec '{spec}'"
        snap = _resolve_hf_snapshot(hub_dir, repo_id)
        if snap is None:
            return None, spec, repo_id, include, "not found in Hugging Face hub cache"
        chosen, err = _find_mmproj_in_snapshot(snap, subfile)
        if chosen is None:
            return None, spec, repo_id, include, err or "matching mmproj not cached"
        return (
            f"/root/.cache/huggingface/hub/{chosen.relative_to(hub_dir).as_posix()}",
            spec,
            repo_id,
            include,
            "",
        )

    if spec.startswith("hf_hub:"):
        rel = spec[len("hf_hub:") :].lstrip("/")
        host_file = hub_dir / rel
        if not host_file.is_file():
            return None, spec, None, (), f"mmproj not found in {hub_dir}"
        return f"/root/.cache/huggingface/hub/{rel}", spec, None, (), ""

    prefix = "/root/.cache/huggingface/hub/"
    if spec.startswith(prefix):
        rel = spec[len(prefix) :].lstrip("/")
        host_file = hub_dir / rel
        if not host_file.is_file():
            return None, spec, None, (), f"mmproj not found in {hub_dir}"
        return f"{prefix}{rel}", spec, None, (), ""

    if not spec.startswith("/") and snap_hint is not None:
        chosen, err = _find_mmproj_in_snapshot(snap_hint, spec)
        if chosen is None:
            return None, spec, None, (), err or f"mmproj '{spec}' not found in snapshot"
        return f"/root/.cache/huggingface/hub/{chosen.relative_to(hub_dir).as_posix()}", spec, None, (), ""

    return spec, spec, None, (), ""


def _resolve_llama_model_entry(
    hf_cache: Path,
    opts: dict[str, Any],
) -> tuple[str | None, str, str | None, tuple[str, ...], str]:
    """Resolve a llama.cpp model config to a container-local `/root/.cache/huggingface/hub/...` path.

    Returns `(resolved_container_path, raw_spec, repo_id, include_patterns, reason)`.
    Never falls back to `hf-repo` so `llama-server` cannot perform internal downloads.
    """
    hub_dir = hf_cache / "hub"
    hf_repo = opts.get("hf-repo")
    hf_file = str(opts["hf-file"]).strip() if opts.get("hf-file") else None

    if hf_repo:
        spec = str(hf_repo).strip()
        repo_id, tag_or_file = _parse_hf_repo_spec(spec)
        selector = hf_file or tag_or_file
        if hf_file:
            include = _hf_file_include_patterns(hf_file)
        elif tag_or_file and tag_or_file.lower().endswith(".gguf"):
            include = _hf_file_include_patterns(tag_or_file)
        elif tag_or_file:
            include = (f"*{tag_or_file}*.gguf",)
        else:
            include = ()

        if not repo_id:
            return None, spec, None, include, f"invalid hf-repo spec '{spec}'"

        snap = _resolve_hf_snapshot(hub_dir, repo_id)
        if snap is None:
            return None, spec, repo_id, include, "not found in Hugging Face hub cache"
        chosen, err = _find_gguf_in_snapshot(snap, selector)
        if chosen is None:
            return None, spec, repo_id, include, err or "matching GGUF not cached"
        rel = chosen.relative_to(hub_dir).as_posix()
        return f"/root/.cache/huggingface/hub/{rel}", spec, repo_id, include, ""

    if opts.get("model"):
        spec = str(opts["model"]).strip()
        if spec.startswith("hf:"):
            repo_id, subfile = _parse_hf_repo_spec(spec)
            include = (
                _hf_file_include_patterns(subfile)
                if subfile and subfile.lower().endswith(".gguf")
                else ((f"*{subfile}*.gguf",) if subfile else ())
            )
            if not repo_id:
                return None, spec, None, include, f"invalid hf model spec '{spec}'"
            snap = _resolve_hf_snapshot(hub_dir, repo_id)
            if snap is None:
                return None, spec, repo_id, include, "not found in Hugging Face hub cache"
            chosen, err = _find_gguf_in_snapshot(snap, subfile)
            if chosen is None:
                return None, spec, repo_id, include, err or "matching GGUF not cached"
            rel = chosen.relative_to(hub_dir).as_posix()
            return f"/root/.cache/huggingface/hub/{rel}", spec, repo_id, include, ""
        if spec.startswith("hf_hub:"):
            rel = spec[len("hf_hub:") :].lstrip("/")
            host_file = hub_dir / rel
            chosen, err = _verify_gguf_shards(host_file)
            if chosen is None:
                return None, spec, None, (), err or f"not found in {hub_dir}"
            return (
                f"/root/.cache/huggingface/hub/{chosen.relative_to(hub_dir).as_posix()}",
                spec,
                None,
                (),
                "",
            )
        prefix = "/root/.cache/huggingface/hub/"
        if spec.startswith(prefix):
            rel = spec[len(prefix) :].lstrip("/")
            host_file = hub_dir / rel
            chosen, err = _verify_gguf_shards(host_file)
            if chosen is None:
                return None, spec, None, (), err or f"not found in {hub_dir}"
            return f"{prefix}{chosen.relative_to(hub_dir).as_posix()}", spec, None, (), ""
        # Direct custom path outside /root/.cache/huggingface/hub/
        return spec, spec, None, (), ""

    return None, "", None, (), "no hf-repo or model path configured"


def _resolve_radiance_model_entry(
    hf_cache: Path,
    spec: str,
) -> tuple[str | None, str | None, tuple[str, ...], str]:
    """Strictly resolve a Radiance `model` spec against `<hf_cache>/hub`.

    Returns `(container_path_or_none, repo_id_or_none, include_patterns, reason)`.
    Never returns a raw HF repo ID.
    """
    hub_dir = hf_cache / "hub"
    spec = spec.strip()
    if spec.startswith("hf:"):
        repo_id, subfile = _parse_hf_repo_spec(spec)
        include = _hf_file_include_patterns(subfile) if subfile else ()
        if not repo_id:
            return None, None, include, f"invalid hf model spec '{spec}'"
        snap = _resolve_hf_snapshot(hub_dir, repo_id)
        if snap is None:
            return None, repo_id, include, "not found in Hugging Face hub cache"
        rel_snap = snap.relative_to(hub_dir)
        if subfile:
            candidate = snap / subfile
            if candidate.exists():
                return f"/models/{(rel_snap / subfile).as_posix()}", repo_id, include, ""
            matches = [m for m in sorted(snap.rglob(subfile)) if m.exists()]
            if matches:
                return f"/models/{matches[0].relative_to(hub_dir).as_posix()}", repo_id, include, ""
            return None, repo_id, include, f"file '{subfile}' not found in cached snapshot"
        rads = [r for r in sorted(snap.rglob("*.rad")) if r.is_file()]
        if len(rads) == 1:
            return f"/models/{rads[0].relative_to(hub_dir).as_posix()}", repo_id, include, ""
        # Directory checkpoint (e.g. safetensors + config.json) or multi-file snapshot
        if any(snap.iterdir()):
            return f"/models/{rel_snap.as_posix()}", repo_id, include, ""
        return None, repo_id, include, "cached snapshot directory is empty"

    if spec.startswith("/models/"):
        rel = spec[len("/models/") :].lstrip("/")
    elif spec.startswith("hf_hub:"):
        rel = spec[len("hf_hub:") :].lstrip("/")
    else:
        rel = spec.lstrip("/")

    host_path = hub_dir / rel
    if host_path.exists():
        return f"/models/{rel}", None, (), ""
    return None, None, (), f"path '{rel}' not found in {hub_dir}"


def build_presets_context(
    cfg: MasterConfig,
    *,
    missing_out: list[MissingModel] | None = None,
) -> dict[str, Any]:
    """Assemble template context for `presets.ini.j2`.

    Resolves all llama.cpp models strictly to cached files under
    `/root/.cache/huggingface/hub/...` and omits uncached models so `llama-server`
    never triggers engine-internal downloads.
    """
    llama_cfg = cfg.raw.get("llama") or {}
    raw_defaults = dict(llama_cfg.get("defaults") or {})
    raw_defaults = _merge_profile_overrides(raw_defaults, llama_cfg.get("profiles"), cfg.hardware.name)
    # Apply effective client parallelism as global default (model entries may override
    # unless CLI --parallel was explicitly forced — handled via cfg.parallel).
    raw_defaults["parallel"] = cfg.parallel

    # Reserve desktop VRAM on discrete GPUs via llama-server's `--fit-target` unless explicitly set.
    if not cfg.hardware.unified_memory and cfg.memory_reserves.min_vram_free_mib > 0:
        raw_defaults.setdefault("fit-target", cfg.memory_reserves.min_vram_free_mib)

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
            k: v for k, v in llama_block.items() if k not in {"preset_name", "profiles"} and v is not None
        }
        opts = _merge_profile_overrides(opts, llama_block.get("profiles"), cfg.hardware.name)

        target_engines = tuple(sorted(engines & LLAMA_ENGINES)) if engines else tuple(sorted(LLAMA_ENGINES))
        resolved_model, raw_spec, repo_id, include_pats, reason = _resolve_llama_model_entry(
            cfg.hf_cache, opts
        )
        if resolved_model is None:
            if missing_out is not None:
                missing_out.append(
                    MissingModel(
                        model_key=str(model_key),
                        display_id=section_name,
                        engine="llama",
                        engines=target_engines,
                        spec=raw_spec,
                        repo_id=repo_id,
                        include=include_pats,
                        reason=reason,
                    )
                )
            continue

        # Also resolve optional draft model (`hf-repo-draft`) strictly from HF cache.
        if opts.get("hf-repo-draft"):
            draft_opts = {"hf-repo": opts["hf-repo-draft"]}
            if opts.get("hf-file-draft"):
                draft_opts["hf-file"] = opts["hf-file-draft"]
            draft_path, draft_spec, draft_repo, draft_inc, draft_reason = _resolve_llama_model_entry(
                cfg.hf_cache, draft_opts
            )
            if draft_path is None:
                if missing_out is not None:
                    missing_out.append(
                        MissingModel(
                            model_key=str(model_key),
                            display_id=f"{section_name} (draft)",
                            engine="llama",
                            engines=target_engines,
                            spec=draft_spec,
                            repo_id=draft_repo,
                            include=draft_inc,
                            reason=f"draft model: {draft_reason}",
                        )
                    )
                continue
            opts["model-draft"] = draft_path
            opts.pop("hf-repo-draft", None)
            opts.pop("hf-file-draft", None)

        # Replace hf-repo / hf-file with resolved local model path so llama-server never downloads.
        opts["model"] = resolved_model
        opts.pop("hf-repo", None)
        opts.pop("hf-file", None)

        # Resolve cached multimodal projector (`mmproj`) unless `no-mmproj` is enabled.
        eff_no_mmproj = opts["no-mmproj"] if "no-mmproj" in opts else raw_defaults.get("no-mmproj", False)
        if _is_truthy_flag(eff_no_mmproj):
            opts.pop("mmproj", None)
        else:
            model_snap = _snapshot_dir_for_container_model_path(cfg.hf_cache, resolved_model)
            if opts.get("mmproj"):
                mm_path, mm_spec, mm_repo, mm_inc, mm_reason = _resolve_llama_mmproj_entry(
                    cfg.hf_cache, str(opts["mmproj"]), snap_hint=model_snap
                )
                if mm_path is None:
                    if missing_out is not None:
                        missing_out.append(
                            MissingModel(
                                model_key=str(model_key),
                                display_id=f"{section_name} (mmproj)",
                                engine="llama",
                                engines=target_engines,
                                spec=mm_spec,
                                repo_id=mm_repo,
                                include=mm_inc,
                                reason=f"mmproj: {mm_reason}",
                            )
                        )
                    continue
                opts["mmproj"] = mm_path
            elif model_snap is not None:
                auto_mm, _ = _find_mmproj_in_snapshot(model_snap)
                if auto_mm is not None:
                    rel_mm = auto_mm.relative_to(cfg.hf_cache / "hub").as_posix()
                    opts["mmproj"] = f"/root/.cache/huggingface/hub/{rel_mm}"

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
    missing_out: list[MissingModel] | None = None,
    warn_missing: bool = False,
) -> tuple[Path, bool]:
    """Render `presets.ini` via Jinja2 into the mounted HF cache directory.

    Skips rewriting if `presets.ini` already exists and is newer than the master
    YAML (`mtime(presets.ini) >= mtime(models-config.yaml)`), unless `force` or
    an explicit `--parallel` override was passed on the CLI.

    Returns `(output_path, was_written)`.
    """
    target = cfg.presets_path
    missing_local: list[MissingModel] = []
    if not force and not parallel_forced and _is_target_newer(target, cfg.path):
        if missing_out is not None or warn_missing:
            build_presets_context(cfg, missing_out=missing_local)
            if missing_out is not None:
                missing_out.extend(missing_local)
            if warn_missing:
                _warn_missing_models(missing_local, cfg.hf_cache)
        return target, False

    ctx = build_presets_context(cfg, missing_out=missing_local)
    if missing_out is not None:
        missing_out.extend(missing_local)
    if warn_missing:
        _warn_missing_models(missing_local, cfg.hf_cache)

    if parallel_forced:
        # When the user explicitly passes `--parallel N` at CLI time, apply it
        # across every section too so per-model `parallel` doesn't hide the flag.
        ctx["global_defaults"]["parallel"] = str(cfg.parallel)
        for sec in ctx["sections"]:
            sec["options"]["parallel"] = str(cfg.parallel)

    tmpl = _load_template("presets.ini.j2")
    rendered = tmpl.render(**ctx)

    _atomic_write_text(target, rendered)
    return target, True


def get_llama_no_webui(cfg: MasterConfig | None) -> bool:
    """Return True if `llama.no_webui` (or `llama.no-webui`) is enabled in master config."""
    if cfg is None:
        return False
    llama_cfg = cfg.raw.get("llama")
    if not isinstance(llama_cfg, dict):
        return False
    return bool(llama_cfg.get("no_webui") or llama_cfg.get("no-webui"))


def get_llama_webui_settings(cfg: MasterConfig) -> dict[str, Any] | None:
    """Return the validated `llama.webui` dict from master config, or None if unset/empty."""
    llama_cfg = cfg.raw.get("llama")
    if not isinstance(llama_cfg, dict):
        return None
    if "webui" not in llama_cfg or llama_cfg["webui"] is None:
        return None
    webui = llama_cfg["webui"]
    if not isinstance(webui, dict):
        die(f"invalid `llama.webui` section in {cfg.path}: expected mapping")
    return dict(webui) if webui else None


def render_llama_webui_json(
    cfg: MasterConfig,
    *,
    force: bool = False,
) -> tuple[Path | None, bool]:
    """Render `llama.webui` to `llama-webui.json` for `llama-server --webui-config-file`.

    Returns `(output_path, was_written)` or `(None, False)` when `llama.webui` is unset/empty.
    """
    webui = get_llama_webui_settings(cfg)
    if not webui:
        return None, False

    target = cfg.llama_webui_config_path
    rendered = json.dumps(webui, indent=2, ensure_ascii=False) + "\n"
    if not force and _is_target_newer(target, cfg.path):
        try:
            if target.read_text(encoding="utf-8") == rendered:
                return target, False
        except OSError:
            pass

    _atomic_write_text(target, rendered)
    return target, True


def import_llama_webui_json(json_path: Path) -> dict[str, Any]:
    """Load and validate an exported llama.cpp Web UI settings JSON file."""
    path = json_path.expanduser().resolve()
    if not path.is_file():
        die(f"Web UI JSON file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        die(f"invalid JSON in {path}: {exc}")
    if not isinstance(data, dict) or not data:
        die(f"Web UI settings file {path} must contain a non-empty JSON object")
    return data


def save_llama_webui_to_yaml(path: Path, webui: dict[str, Any]) -> None:
    """Persist `llama.webui:` in `models-config.yaml`, preserving surrounding comments."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)

    dumped = yaml.safe_dump({"webui": webui}, sort_keys=False, default_flow_style=False, allow_unicode=True)
    indented_block = [f"  {ln}" if ln.strip() else ln for ln in dumped.splitlines(keepends=True)]

    llama_start: int | None = None
    llama_end = len(lines)
    for i, line in enumerate(lines):
        if re.match(r"^llama\s*:\s*(?:#.*)?$", line):
            llama_start = i
            continue
        if llama_start is not None and line and not line[0].isspace() and not line.lstrip().startswith("#"):
            llama_end = i
            break

    if llama_start is None:
        suffix = "\n" if text and not text.endswith("\n") else ""
        path.write_text(text + f"{suffix}llama:\n" + "".join(indented_block), encoding="utf-8")
        return

    # Find an existing `  webui:` child block inside `llama:` (indent == 2).
    block = lines[llama_start:llama_end]
    webui_start: int | None = None
    webui_end = len(block)
    for i in range(1, len(block)):
        ln = block[i]
        if re.match(r"^  webui\s*:\s*(?:#.*)?$", ln):
            webui_start = i
            continue
        if webui_start is not None:
            stripped = ln.lstrip()
            if stripped and not stripped.startswith("#"):
                indent = len(ln) - len(stripped)
                if indent <= 2:
                    webui_end = i
                    break

    if webui_start is not None:
        new_block = block[:webui_start] + indented_block + block[webui_end:]
    else:
        insert_at = len(block)
        while insert_at > 1 and not block[insert_at - 1].strip():
            insert_at -= 1
        if block and insert_at > 0 and not block[insert_at - 1].endswith("\n"):
            block[insert_at - 1] += "\n"
        new_block = block[:insert_at] + indented_block + block[insert_at:]

    path.write_text("".join(lines[:llama_start] + new_block + lines[llama_end:]), encoding="utf-8")


def _warn_missing_models(missing: list[MissingModel], hf_cache: Path) -> None:
    """Emit clear stderr warnings for models omitted because they are not in `<hf_cache>/hub`."""
    for m in missing:
        hint = f"  -> {format_models_add_command(m)}" if m.repo_id else ""
        print(
            f"Warning: omitting uncached {m.engine} model '{m.display_id}' "
            f"({m.reason}; cache: {hf_cache / 'hub'}).{hint}",
            file=sys.stderr,
        )


def resolve_hf_model_path(hf_cache: Path, relative_or_repo: str) -> str | None:
    """Resolve a Radiance `model` spec to a `/models/...` path inside the container.

    Supported specs in `models-config.yaml`:
      - Already starting with `/models/` -> returned unchanged.
      - `hf_hub:<relative path under hf_cache/hub>` -> `/models/<rel>`.
      - `hf:<owner/repo>:<filename>` -> resolves latest snapshot under
        `hf_cache/hub/models--<owner>--<repo>/snapshots/<rev>/<filename>`
        into `/models/models--...`, or returns `None` if not cached.
      - `hf:<owner/repo>` -> resolves latest snapshot file/dir into `/models/models--...`,
        or returns `None` if not cached.
      - Plain relative path -> `/models/<path>`.

    Never falls back to returning a raw Hugging Face `owner/repo` ID (prevents
    Radiance from performing container-internal downloads).
    """
    if relative_or_repo.startswith("/models/"):
        return relative_or_repo
    if relative_or_repo.startswith("hf_hub:"):
        rel = relative_or_repo[len("hf_hub:") :].lstrip("/")
        return f"/models/{rel}"
    if relative_or_repo.startswith("hf:"):
        resolved, _, _, _ = _resolve_radiance_model_entry(hf_cache, relative_or_repo)
        return resolved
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
    container_network: str | None = None,
    parallel_forced: bool = False,
    missing_out: list[MissingModel] | None = None,
) -> dict[str, Any]:
    """Build the pure Radiance YAML dict (`server`, `memory`, `scheduler`, `models`, ...).

    Only includes models verified present in `<hf_cache>/hub`; never emits raw
    HF repo IDs that would trigger Radiance-internal downloads.
    """
    rad_cfg = cfg.raw.get("radiance") or {}
    if not isinstance(rad_cfg, dict):
        die(f"invalid `radiance` section in {cfg.path}: expected mapping")

    server: dict[str, Any] = dict(rad_cfg.get("server") or {})
    # With --network host (default), bind 127.0.0.1 unless --lan is set.
    # On a user-defined bridge network (e.g. llama-paddock behind a TLS proxy), bind
    # 0.0.0.0 inside the isolated container namespace while the host port stays
    # bound strictly to 127.0.0.1 unless --lan is passed.
    bridge_network = bool(container_network and container_network != "host")
    server["host"] = "0.0.0.0" if (lan or bridge_network) else "127.0.0.1"  # noqa: S104 - isolated container net or explicit --lan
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
        if cfg.hardware.unified_memory:
            memory["gpu-headroom-mib"] = max(
                cfg.memory_reserves.min_vram_free_mib,
                cfg.hardware.radiance_gpu_headroom_mib,
            )
        else:
            memory["gpu-headroom-mib"] = cfg.memory_reserves.min_vram_free_mib
    if "host-headroom-mib" not in memory and cfg.memory_reserves.min_ram_free_mib > 0:
        memory["host-headroom-mib"] = cfg.memory_reserves.min_ram_free_mib
    if "host-mib" not in memory:
        eff_ram = cfg.memory_reserves.effective_container_ram_mib(cfg.hardware.ram_mib)
        if eff_ram is not None:
            memory["host-mib"] = eff_ram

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
    pool_entries: list[tuple[str, dict[str, Any]]] = []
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

        m_opts = {k: v for k, v in rad_block.items() if k not in {"id", "profiles"} and v is not None}
        m_opts = _merge_profile_overrides(m_opts, rad_block.get("profiles"), cfg.hardware.name)

        rad_id = str(rad_block.get("id") or model_key)

        if "pool" in m_opts and "model" not in m_opts:
            pool_entries.append((rad_id, m_opts))
            continue

        if "model" in m_opts:
            raw_spec = str(m_opts["model"])
            resolved, repo_id, include_pats, reason = _resolve_radiance_model_entry(cfg.hf_cache, raw_spec)
            if resolved is None:
                if missing_out is not None:
                    missing_out.append(
                        MissingModel(
                            model_key=str(model_key),
                            display_id=rad_id,
                            engine="radiance",
                            engines=("radiance",),
                            spec=raw_spec,
                            repo_id=repo_id,
                            include=include_pats,
                            reason=reason,
                        )
                    )
                continue
            m_opts["model"] = resolved
        else:
            # No model path and no virtual pool -> skip invalid entry
            continue

        # Normalize legacy/invalid `placement: vram` (e.g. from older skeleton configs)
        # to Radiance's valid `all_vram` mode.
        if m_opts.get("placement") == "vram":
            m_opts["placement"] = "all_vram"

        # Apply unified-memory adjustments for Strix Halo unless overridden per profile.
        if cfg.hardware.unified_memory:
            prof_block = (rad_block.get("profiles") or {}).get(cfg.hardware.name) or {}
            if "placement" not in prof_block and m_opts.get("placement") == "expert_tiered":
                m_opts["placement"] = "all_vram"
                m_opts.pop("host-pool-mib", None)
            if "prefix-cache-mib" not in prof_block:
                m_opts.pop("prefix-cache-mib", None)

        # Client parallelism -> max-num-seqs
        if parallel_forced or "max-num-seqs" not in m_opts or m_opts.get("max-num-seqs") == "auto":
            m_opts["max-num-seqs"] = cfg.parallel
        if "tp" not in m_opts:
            m_opts["tp"] = 1

        models_out[rad_id] = m_opts

    # Include virtual pool entries only when at least one backing model is present.
    for pool_id, p_opts in pool_entries:
        pool_members = p_opts.get("pool")
        if isinstance(pool_members, list):
            kept = [m for m in pool_members if m in models_out]
            if not kept:
                continue
            p_opts = dict(p_opts)
            p_opts["pool"] = kept
        models_out[pool_id] = p_opts

    doc["models"] = models_out
    if rad_cfg.get("groups"):
        doc["groups"] = dict(rad_cfg["groups"])
    return doc


def get_radiance_container_ram_mib(cfg: MasterConfig) -> int | None:
    """Return effective container `--memory` limit for Radiance, honoring explicit `radiance.memory.host-mib`.

    If `radiance.memory.host-mib` (or its active hardware profile override) is set higher than
    `hardware.max_llm_ram_mib`, raise the Radiance container cgroup cap to at least `host-mib`
    so large `expert_tiered` models (e.g. Mistral 5 Nano) are not silently OOM-killed by a lower
    global cap.
    """
    eff_ram = cfg.memory_reserves.effective_container_ram_mib(cfg.hardware.ram_mib)
    if eff_ram is None:
        return None
    rad_cfg = cfg.raw.get("radiance")
    if not isinstance(rad_cfg, dict):
        return eff_ram
    memory = _merge_profile_overrides(
        dict(rad_cfg.get("memory") or {}),
        rad_cfg.get("profiles"),
        cfg.hardware.name,
    )
    explicit_host = memory.get("host-mib")
    if isinstance(explicit_host, int | float) and not isinstance(explicit_host, bool) and explicit_host > 0:
        return max(eff_ram, int(explicit_host))
    return eff_ram


def check_radiance_host_pool_warnings(doc: dict[str, Any], cfg: MasterConfig) -> list[str]:
    """Return actionable warnings when a Radiance model's `host-pool-mib` exceeds configured host RAM."""
    warnings: list[str] = []
    models = doc.get("models")
    if not isinstance(models, dict):
        return warnings

    raw_mem = doc.get("memory")
    memory: dict[str, Any] = raw_mem if isinstance(raw_mem, dict) else {}
    host_mib_raw = memory.get("host-mib")
    host_mib = (
        int(host_mib_raw)
        if isinstance(host_mib_raw, int | float) and not isinstance(host_mib_raw, bool) and host_mib_raw > 0
        else None
    )
    headroom_raw = memory.get("host-headroom-mib")
    headroom_mib = (
        int(headroom_raw)
        if isinstance(headroom_raw, int | float) and not isinstance(headroom_raw, bool) and headroom_raw > 0
        else 0
    )

    for model_id, m_opts in models.items():
        if not isinstance(m_opts, dict):
            continue
        pool_raw = m_opts.get("host-pool-mib")
        if not isinstance(pool_raw, int | float) or isinstance(pool_raw, bool) or pool_raw <= 0:
            continue
        pool_mib = int(pool_raw)
        if host_mib is not None and pool_mib > host_mib:
            warnings.append(
                f"Radiance model '{model_id}' requests host-pool-mib={pool_mib} MiB, which exceeds "
                f"memory.host-mib={host_mib} MiB. Raise hardware.max_llm_ram_mib (or set null) / "
                "radiance.memory.host-mib, or reduce host-pool-mib with `weights-disk-tier: true`."
            )
        elif cfg.hardware.ram_mib is not None and headroom_mib > 0:
            avail_mib = cfg.hardware.ram_mib - headroom_mib
            if pool_mib > avail_mib:
                warnings.append(
                    f"Radiance model '{model_id}' requests host-pool-mib={pool_mib} MiB, which exceeds "
                    f"available host RAM after headroom ({avail_mib} MiB = {cfg.hardware.ram_mib} MiB - "
                    f"{headroom_mib} MiB). Lower hardware.min_ram_free_mib / "
                    "radiance.memory.host-headroom-mib, or reduce host-pool-mib with "
                    "`weights-disk-tier: true`."
                )
    return warnings


def render_radiance_yaml(
    cfg: MasterConfig,
    *,
    port: int = DEFAULT_PORT,
    lan: bool = False,
    api_key_env: str | None = None,
    container_network: str | None = None,
    force: bool = False,
    parallel_forced: bool = False,
    missing_out: list[MissingModel] | None = None,
    warn_missing: bool = False,
) -> tuple[Path, bool]:
    """Render Radiance's config YAML via Jinja2.

    Always regenerates when `force`, `parallel_forced`, or runtime port/auth
    changed; otherwise respects the same mtime guard as `presets.ini`.
    """
    target = cfg.radiance_config_path
    missing_local: list[MissingModel] = []
    doc = build_radiance_doc(
        cfg,
        port=port,
        lan=lan,
        api_key_env=api_key_env,
        container_network=container_network,
        parallel_forced=parallel_forced,
        missing_out=missing_local,
    )
    if missing_out is not None:
        missing_out.extend(missing_local)
    if warn_missing:
        _warn_missing_models(missing_local, cfg.hf_cache)
    for warning in check_radiance_host_pool_warnings(doc, cfg):
        print(f"Warning: {warning}", file=sys.stderr)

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

    _atomic_write_text(target, full)
    return target, True


def inspect_target_models(cfg: MasterConfig, target: str) -> TargetModelCheck:
    """Inspect configured models for `target` and split them into cached vs missing."""
    engine = "radiance" if target == "radiance" else "llama"
    available: list[AvailableModel] = []
    missing: list[MissingModel] = []
    models = cfg.raw.get("models") or {}
    if not isinstance(models, dict):
        return TargetModelCheck(target=target, engine=engine, available=[], missing=[])

    for model_key, entry in models.items():
        if not isinstance(entry, dict) or entry.get("enabled", True) is False:
            continue
        engines = set(entry.get("engines") or [])

        if engine == "radiance":
            rad_block = entry.get("radiance")
            if not rad_block or not isinstance(rad_block, dict):
                continue
            if engines and "radiance" not in engines:
                continue
            m_opts = {k: v for k, v in rad_block.items() if k not in {"id", "profiles"} and v is not None}
            m_opts = _merge_profile_overrides(m_opts, rad_block.get("profiles"), cfg.hardware.name)
            rad_id = str(rad_block.get("id") or model_key)
            if "model" not in m_opts:
                continue
            raw_spec = str(m_opts["model"])
            resolved, repo_id, include_pats, reason = _resolve_radiance_model_entry(cfg.hf_cache, raw_spec)
            if resolved is None:
                missing.append(
                    MissingModel(
                        model_key=str(model_key),
                        display_id=rad_id,
                        engine="radiance",
                        engines=("radiance",),
                        spec=raw_spec,
                        repo_id=repo_id,
                        include=include_pats,
                        reason=reason,
                    )
                )
            else:
                available.append(
                    AvailableModel(
                        model_key=str(model_key),
                        display_id=rad_id,
                        engine="radiance",
                        engines=("radiance",),
                        resolved_path=resolved,
                    )
                )
        else:
            llama_block = entry.get("llama")
            if not llama_block or not isinstance(llama_block, dict):
                continue
            if engines and target not in engines:
                continue
            section_name = str(llama_block.get("preset_name") or llama_block.get("hf-repo") or model_key)
            opts = {
                k: v for k, v in llama_block.items() if k not in {"preset_name", "profiles"} and v is not None
            }
            opts = _merge_profile_overrides(opts, llama_block.get("profiles"), cfg.hardware.name)
            target_engines = (
                tuple(sorted(engines & LLAMA_ENGINES)) if engines else tuple(sorted(LLAMA_ENGINES))
            )
            resolved, raw_spec, repo_id, include_pats, reason = _resolve_llama_model_entry(cfg.hf_cache, opts)
            if resolved is None:
                missing.append(
                    MissingModel(
                        model_key=str(model_key),
                        display_id=section_name,
                        engine="llama",
                        engines=target_engines,
                        spec=raw_spec,
                        repo_id=repo_id,
                        include=include_pats,
                        reason=reason,
                    )
                )
                continue
            if opts.get("hf-repo-draft"):
                draft_opts = {"hf-repo": opts["hf-repo-draft"]}
                if opts.get("hf-file-draft"):
                    draft_opts["hf-file"] = opts["hf-file-draft"]
                draft_path, draft_spec, draft_repo, draft_inc, draft_reason = _resolve_llama_model_entry(
                    cfg.hf_cache, draft_opts
                )
                if draft_path is None:
                    missing.append(
                        MissingModel(
                            model_key=str(model_key),
                            display_id=f"{section_name} (draft)",
                            engine="llama",
                            engines=target_engines,
                            spec=draft_spec,
                            repo_id=draft_repo,
                            include=draft_inc,
                            reason=f"draft model: {draft_reason}",
                        )
                    )
                    continue
            llama_defaults = (cfg.raw.get("llama") or {}).get("defaults") or {}
            eff_no_mmproj = (
                opts["no-mmproj"] if "no-mmproj" in opts else llama_defaults.get("no-mmproj", False)
            )
            if not _is_truthy_flag(eff_no_mmproj) and opts.get("mmproj"):
                model_snap = _snapshot_dir_for_container_model_path(cfg.hf_cache, resolved)
                mm_path, mm_spec, mm_repo, mm_inc, mm_reason = _resolve_llama_mmproj_entry(
                    cfg.hf_cache, str(opts["mmproj"]), snap_hint=model_snap
                )
                if mm_path is None:
                    missing.append(
                        MissingModel(
                            model_key=str(model_key),
                            display_id=f"{section_name} (mmproj)",
                            engine="llama",
                            engines=target_engines,
                            spec=mm_spec,
                            repo_id=mm_repo,
                            include=mm_inc,
                            reason=f"mmproj: {mm_reason}",
                        )
                    )
                    continue
            available.append(
                AvailableModel(
                    model_key=str(model_key),
                    display_id=section_name,
                    engine="llama",
                    engines=target_engines,
                    resolved_path=resolved,
                )
            )

    return TargetModelCheck(target=target, engine=engine, available=available, missing=missing)


def inspect_all_models(cfg: MasterConfig) -> dict[str, TargetModelCheck]:
    """Inspect cache availability across all canonical targets."""
    return {
        target: inspect_target_models(cfg, target) for target in ("llama-rocm", "llama-vulkan", "radiance")
    }


def read_gguf_architecture(path: Path, *, max_kv: int = 128) -> str | None:
    """Read ``general.architecture`` from a GGUF v2/v3 header, or return None if unavailable."""
    try:
        with path.open("rb") as fh:
            header = fh.read(24)
            if len(header) < 24 or header[:4] != b"GGUF":
                return None
            version, _n_tensors, n_kv = struct.unpack("<IQQ", header[4:24])
            if version not in {2, 3}:
                return None

            def _read_exact(n: int) -> bytes | None:
                data = fh.read(n)
                return data if len(data) == n else None

            def _read_str(*, max_len: int = 65536) -> str | None:
                raw_len = _read_exact(8)
                if raw_len is None:
                    return None
                slen = struct.unpack("<Q", raw_len)[0]
                if slen > max_len:
                    return None
                raw = _read_exact(slen)
                return raw.decode("utf-8", "replace") if raw is not None else None

            def _skip_value(vtype: int, depth: int = 0) -> bool:
                if depth > 4:
                    return False
                if vtype in _GGUF_SCALAR_SIZES:
                    fh.seek(_GGUF_SCALAR_SIZES[vtype], os.SEEK_CUR)
                    return True
                if vtype == 8:  # STRING
                    raw_len = _read_exact(8)
                    if raw_len is None:
                        return False
                    slen = struct.unpack("<Q", raw_len)[0]
                    fh.seek(slen, os.SEEK_CUR)
                    return True
                if vtype == 9:  # ARRAY
                    arr_hdr = _read_exact(12)
                    if arr_hdr is None:
                        return False
                    elem_type, count = struct.unpack("<IQ", arr_hdr)
                    if elem_type in _GGUF_SCALAR_SIZES:
                        fh.seek(count * _GGUF_SCALAR_SIZES[elem_type], os.SEEK_CUR)
                        return True
                    if count > 200_000:
                        return False
                    return all(_skip_value(elem_type, depth + 1) for _ in range(count))
                return False

            for _ in range(min(n_kv, max_kv)):
                key = _read_str(max_len=1024)
                if key is None:
                    return None
                raw_type = _read_exact(4)
                if raw_type is None:
                    return None
                vtype = struct.unpack("<I", raw_type)[0]
                if key == "general.architecture" and vtype == 8:
                    return _read_str(max_len=256)
                if not _skip_value(vtype):
                    return None
    except OSError:
        return None
    return None


def _classify_gguf_kind_and_engines(arch: str | None) -> tuple[str, list[str]]:
    """Map GGUF ``general.architecture`` to ``(kind, supported_engines)``."""
    if arch:
        low = arch.strip().lower()
        if low in _NON_LLM_GGUF_AUDIO_ARCHS or low.startswith(("parakeet", "whisper")):
            return "gguf-audio", []
        if low in _NON_LLM_GGUF_IMAGE_ARCHS:
            return "gguf-image", []
    return "gguf", ["llama-rocm", "llama-vulkan"]


def scan_hf_cache(hf_cache: Path) -> list[ScannedModel]:
    """Scan `<hf_cache>/hub/models--*` and classify each cached model by engine."""
    hub_dir = hf_cache / "hub"
    results: list[ScannedModel] = []
    if not hub_dir.is_dir():
        return results

    for model_dir in sorted(hub_dir.glob("models--*")):
        if not model_dir.is_dir():
            continue
        raw_name = model_dir.name[len("models--") :]
        parts = raw_name.split("--", 1)
        repo_id = f"{parts[0]}/{parts[1]}" if len(parts) == 2 else raw_name

        snap = _resolve_hf_snapshot(hub_dir, repo_id)
        if snap is None:
            continue

        rad_files = sorted(snap.rglob("*.rad"))
        gguf_files = [f for f in sorted(snap.rglob("*.gguf")) if "mmproj" not in f.name.lower()]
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
            arch = read_gguf_architecture(gguf_files[0])
            kind, engines = _classify_gguf_kind_and_engines(arch)
            results.append(
                ScannedModel(
                    repo_id=repo_id,
                    kind=kind,
                    engines=engines,
                    files=[str(f.relative_to(hub_dir)) for f in gguf_files],
                    quant_tags=quants,
                    architecture=arch,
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


def get_container_network(cfg: MasterConfig | None, override: str | None = None) -> str | None:
    """Resolve optional shared container network (CLI > env > models-config.yaml).

    Returning `None` keeps engine defaults (`--network host` for Radiance,
    default bridge for llama.cpp). Passing `default` or `none` explicitly opts
    out of a configured network.
    """
    candidates: list[str | None] = [override, os.environ.get("LLAMA_HANDLER_NETWORK")]
    if cfg is not None:
        raw_net = cfg.raw.get("network")
        if isinstance(raw_net, str):
            candidates.append(raw_net)
    for raw in candidates:
        if raw is None:
            continue
        tok = raw.strip()
        if not tok:
            continue
        if tok.lower() in {"default", "none"}:
            return None
        return tok
    return None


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
