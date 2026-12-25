# ADR-001: Single Master YAML, Strict Offline HF Cache Resolution & Atomic Parent-Directory Reloads

- **Status**: Implemented ([#76](https://github.com/jtiemer/llama-handler/issues/76), [#85](https://github.com/jtiemer/llama-handler/issues/85), [#88](https://github.com/jtiemer/llama-handler/issues/88), [#90](https://github.com/jtiemer/llama-handler/issues/90), [#98](https://github.com/jtiemer/llama-handler/issues/98))
- **Date**: 2026-12-25

---

## Context

`llama-handler` drives two distinct inference engines (`llama.cpp` via INI `presets.ini` and `Radiance` via YAML
`radiance.yaml`) sharing one local Hugging Face model cache (`~/.cache/huggingface/hub`). Managing these files
independently caused four recurring failure modes:

1. **Silent engine-internal downloads**: Passing raw `owner/repo` IDs let `llama-server` or `radiance` download
   multi-gigabyte weights inside container layers or writable caches without auth feedback or shared deduplication.
2. **YAML 1.1 boolean footgun**: PyYAML's `yaml.safe_load()` parses unquoted `on`/`off` (used by `llama.cpp`
   `flash-attn: on`, `lazy-mode: on`, and Radiance `draft-coupling: on`, `prefill-tail-snapshot: off`) as Python
   booleans `True`/`False`, which engines reject or misinterpret.
3. **Stale inodes on live reload**: Single-file bind mounts (`-v .../radiance.yaml:/etc/radiance/radiance.yaml:ro`)
   pin the original inode in Linux VFS. When `llama-handler` writes updated configs atomically via temp-file +
   `os.replace()`, the running container keeps reading the deleted old inode until restarted.
4. **Non-root container unreadable files**: `tempfile.NamedTemporaryFile` defaults to `0o600`, which non-root
   container users (such as Radiance `2.13.0+` running as UID `65532`) cannot read.

## Decision

1. **One master YAML (`models-config.yaml`) + Jinja2 rendering**:
   - Users edit only `~/.config/llama-handler/models-config.yaml`.
   - `presets.ini`, `radiance.yaml`, and `llama-webui.json` are generated atomically with do-not-edit headers and
     respect an mtime guard unless `--force-render` or `--parallel` is passed.
2. **Strict offline HF cache resolution (`HF_HUB_OFFLINE=1` + `:ro` mounts)**:
   - Containers always run with `HF_HUB_OFFLINE=1` and read-only cache mounts (`<hf_cache>:/root/.cache/huggingface:ro`
     or `<hf_cache>/hub:/models:ro`).
   - Renderers resolve every `hf:` / `hf-repo:` reference strictly to verified local snapshot files (including
     multi-shard GGUF completeness checks and local `*mmproj*.gguf` resolution when `no-mmproj` is disabled).
   - Uncached models are omitted with an actionable warning and optional background `hf` CLI download; configs update
     automatically once the download completes.
   - `scan_hf_cache()` inspects GGUF `general.architecture` headers directly to exclude non-LLM audio/image GGUFs
     (e.g. Parakeet/Whisper) from LLM engine targets.
3. **YAML 1.2 loader (`_Yaml12SafeLoader`)**:
   - `load_yaml_safe()` strips YAML 1.1 implicit boolean resolvers for `on`/`off`/`yes`/`no` so only `true`/`false`
     become booleans while `on`/`off` stay strings.
4. **Atomic `0o644` writes + parent-directory `:ro` mounts**:
   - `_atomic_write_text()` explicitly `chmod(0o644)`s the temporary file before `os.replace()` so non-root containers
     can always read rendered configs.
   - Containers mount the generated config **parent directory** read-only (`generated/:/etc/radiance:ro`,
     `generated/:/etc/llama-handler:ro`) so live `POST /admin/reload` immediately sees newly replaced files without
     restarting the container.

## Consequences

- **Positive**: Zero surprise downloads inside containers; live Radiance reloads work after `models-config.yaml` edits
  without dropping resident models; non-root container upgrades (`UID 65532`) work seamlessly.
- **Trade-off**: All files inside `generated/` are visible read-only inside the container, so secrets (such as
  `RADIANCE_API_KEY` or `proxy.env`) must **never** be placed inside `generated/` (they live in environment variables
  or `0600` files outside `generated/`).
