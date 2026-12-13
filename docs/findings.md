# llama-handler findings (F1–F13)

## Background & target environment

**Images** (matching `BACKENDS` in the script):

- `ghcr.io/ggml-org/llama.cpp:server-rocm`
- `ghcr.io/ggml-org/llama.cpp:server-vulkan`

**Verified working baseline** — the ROCm container (the script's
`build_create_cmd` reproduces this):

```
podman run -d --name llama-rocm \
  --device /dev/kfd --device /dev/dri \
  --annotation run.oci.keep_original_groups=1 \
  --security-opt seccomp=unconfined --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8080:8080 \
  ghcr.io/ggml-org/llama.cpp:server-rocm \
  --models-preset /root/.cache/huggingface/presets.ini \
  --host 0.0.0.0
```

**Host hardware:**

- GPU: AMD Radeon AI Pro R9700, 32 GB VRAM
- Model storage: SSD (`~/.cache/huggingface`)

**Open question (deployment tuning, not a script defect):** `presets.ini`
configuration for `unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M` — a Mixture-of-Experts
model (~20 GB of weights at Q4_K_M, so it fits the 32 GB card with modest
context). Best context size, batch size, and MoE offload parameters are
unverified.

> **Update (resolved):** Verified on the R9700 (32 GiB VRAM) using
> `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` (`n-gpu-layers = all`, `flash-attn = on`,
> `ctx-size = 262144` with `q8_0` KV cache, `override-tensor = per_layer_token_embd=CPU`,
> `load-mode = mmap`, `lazy-mode = on`, built-in `draft-mtp` depth 2) and on
> Radiance via `davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4` (`tp: 1`, `kv-cache-dtype: i8`,
> `max-model-len: 200000`, `num-speculative-tokens: 2`). Working templates live in
> [`examples/models-config.yaml`](../examples/models-config.yaml).

## Current state (verified 2026-12-06)

- `python3 llama-handler capabilities` runs clean.
- `llama-rocm` container running, mapped `0.0.0.0:8080->8080/tcp`.
- `~/.cache/huggingface/presets.ini` exists (the file the script mounts and
  points `--models-preset` at).
- Live `/models` response contains the fields the script reads: `id`,
  `status.value`, `source`, `sidecars`. The parsing layer matches the real API.

## Component map

| Component | Lines | Role |
|---|---|---|
| Config constants | 18–36 | Env overrides (`LLAMA_HANDLER_HOST/PORT/HF_CACHE`); `BACKENDS` table (rocm: `/dev/kfd` + `/dev/dri`; vulkan: `/dev/dri`) |
| `CAPABILITIES_TEXT` | 38–62 | Hand-written help overview |
| `die` / `run_cmd` | 65–84 | Error exit; subprocess wrapper that propagates podman exit codes + stderr |
| `api_request` / `fetch_models` | 87–125 | urllib JSON client; extracts `error.message` from HTTP error bodies; supports `?reload=1` |
| `resolve_model` | 128–138 | Resolves a 1-based index or exact model `id` |
| `wait_for_status` | 141–162 | Polls `/models` every 1 s until a model reaches the desired state; bails on `failed`; timeout |
| `container_exists` / `container_info` | 165–175 | `podman container exists` / `podman inspect` |
| `build_create_cmd` | 178–221 | Builds the `podman run` command: GPU devices, seccomp/ipc opts, HF cache mount, port map, `--models-preset`, optional `--models-max` / `--models-memory-margin`, plus `--extra` flags |
| `cmd_status` | 228–249 | Prints container states + server reachability |
| `cmd_create` | 252–278 | `--replace` handling, sibling-backend port note, create |
| `cmd_start` / `cmd_stop` | 281–294 | Lifecycle passthrough |
| `cmd_update` | 297–329 | Pull latest image, `rm -f`, replay saved `CreateCommand` or rebuild from defaults |
| `cmd_models` / `cmd_load` / `cmd_unload` / `cmd_reload` | 332–405 | Table view; load/unload with status waiting; presets-only reload or unload→reload→load cycle |
| `build_parser` | 408–483 | Global flags + 9 subcommands with aliases |

## Findings

Severity: **bug** = wrong behavior today; **risk** = fails or surprises under
plausible conditions; **ops/security** = deployment posture; **polish** = quality only.

### F1 — Global flags rejected after subcommand (UX, verified)

`--host`, `--port`, `--hf-cache`, `--preset-file` are defined on the root parser only.
With argparse subparsers, options after the subcommand are not recognized:

```
$ llama-handler models --port 9999
llama-handler: error: unrecognized arguments: --port 9999
```

Users must write `llama-handler --port 9999 models`. Verified live.

### F2 — `--extra` with spaces produces a single malformed argument (bug, code-certain)

`cmd.extend(extra_args)` (line 220) appends each `--extra` value verbatim as one
argv element. `--extra "--ctx-size 4096"` yields the single element
`"--ctx-size 4096"`, which llama-server sees as one unrecognized argument and rejects.
Only `=`-style flags (`--extra "--ctx-size=4096"`) work. Fix: `shlex.split` each value.

### F3 — Create/update never verify the server actually started (reliability)

`cmd_create` / `cmd_update` exit 0 as soon as `podman run -d` returns. "Started" does
not mean "healthy": a bad `presets.ini`, GPU init failure, or crash-loop produces a
success message and a dead endpoint. There is no post-start health poll and no log
tail on failure. There is also no `logs` subcommand to inspect what happened.

### F4 — `presets.ini` existence never validated (reliability)

Nothing checks that the preset file exists on the host before mounting. If missing,
podman mounts an empty directory (or fails opaquely) and the server dies on the
missing `--models-preset` path — again ending in the F3 silent-success path.

### F5 — No restart policy or systemd/quadlet integration (ops)

No `--restart` flag and no unit generation. After a reboot or container crash the
server stays down until a manual `start`. (Note: rootless podman restart policies
require `systemctl --user enable podman-restart.service`.)

### F6 — Uniform, broad security posture on both backends (security)

`build_create_cmd` applies `--security-opt seccomp=unconfined`, `--ipc=host`, and
(the rocm path) `/dev/kfd` to **both** backends. Vulkan needs none of those.
Separately, the server binds `0.0.0.0` (verified live) with no API authentication —
the inference endpoint is exposed to the whole LAN by default.

### F7 — Commands assume the configured port, not the container's actual binding (correctness risk)

`cmd_status` and every model command target `--host:--port` as configured. If a
container was created with a different `--port`, commands silently hit the wrong
endpoint or fail with confusing errors. The actual host binding is available from
`podman inspect` and could be auto-detected or at least displayed.

Related: `cmd_update` replays the saved `CreateCommand` only if
`create_cmd[0] == "podman"`; if podman recorded an absolute path (e.g.
`/usr/bin/podman`), saved args are silently discarded in favor of defaults, with
only a vague "Creating with configured arguments..." message. [INFERENCE: depends on
how podman normalizes `CreateCommand` on this system; the fallback branch itself is
in the code.]

### F8 — `CAPABILITIES_TEXT` duplicates argparse and has already drifted (maintenance)

The hand-written overview lists `--port` as a *create* option (it is a global flag),
omits `--extra`, `--reset-args`, and every alias (`caps`, `help-all`, `list`, `ls`).
Any future parser change can silently desync this text.

### F9 — `api_request` exits on error instead of returning (design)

Every HTTP failure calls `die()` → `SystemExit`. `cmd_status` works around this with
`except SystemExit`, which is fragile and blocks retry logic for transient errors.
A `try_api(...) -> dict | None` convention would be cleaner.

### F10 — `die()` untyped, leaving dead guards (polish)

`die` is annotated `-> None` instead of `NoReturn`, so three
`raise AssertionError("unreachable")` guards (lines 84, 138, 162) exist purely to
satisfy static analysis. They are dead at runtime.

### F11 — Numeric model IDs shadowed by index semantics (polish)

`resolve_model` treats any all-digit selector as a 1-based index. A model whose `id`
is literally `"3"` could never be selected by ID. Prefer exact-ID match before
numeric fallback.

### F12 — `reload <target>` resolves before the preset reload (polish)

The unload→reload→load cycle resolves the model *before* reloading `presets.ini`.
If the model was removed from presets in the meantime, the final `POST /models/load`
404s. The error is caught, but the message does not say "the model disappeared from
presets.ini".

### F13 — Repo hygiene

Stray `__pycache__/llama-handlercpython-314.pyc` — something imported the dash-named
script as a module. Cruft; delete.
