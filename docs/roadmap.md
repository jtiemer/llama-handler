# Roadmap

Current release: **`v0.2.1`**.
Detailed release history: [CHANGELOG.md](../CHANGELOG.md).

## Current Status

Core CLI, engine management (`llama-rocm`, `llama-vulkan`, `radiance`), hardware profiles
(`r9700`, `strix-halo`, `generic`), VRAM/RAM reserves, Hugging Face downloads, Web UI isolation
& persistence, consolidated Parquet metrics, and the opt-in `pi-agent` benchmark harness
(including `--resume` with session repair) are implemented and tested.

## Up Next

Relative priority legend: **`P1`** immediate/foundational → **`P2`** high → **`P3`** medium → **`P4`** later/stabilization.

### Priority Summary

| Priority | Item | Area | Rationale |
| --- | --- | --- | --- |
| **P1** | **#71** CLI overhaul (`--help`, completion, manpage, `lha`) | CLI & UX | Sets the canonical `<action> <engine> [model]` grammar & hardware flags before adding more engines |
| **P1** | **#66** Paiton engine support (LLMs, media servers, jobs) | Engines | Immediate R9700 throughput unlock (Qwen4-35B-A3B) + vLLM `/metrics` & per-model container switching |
| **P1** | Live benchmark sweeps (`p4` / `p6`) | Benchmarks | Evaluate `llama.cpp`, `Radiance`, and `Paiton` on `code` + arXiv `text` benchmarks |
| **P2** | **#73** Cross-platform dependency checker & installer (`check`/`install requirements`) | CLI & Ops | Ensures per-command preflight checks & version-compatible installs across Linux/WSL2/macOS before adding media engines |
| **P2** | **#68** Image generation (`FLUX.2 klein 4B`, `sd-vulkan`/`sd-rocm`) | Media Engines | Smallest footprint (~2–3 GB C++ `sd-server`), near-Paiton speed, unlocks GGUF image & Wan/LTX video |
| **P2** | **#69** Video + audio generation (`MiniMax H3`, shared ROCm) | Media Engines | Establishes one shared open-source ROCm/AITER/ComfyUI base reused across heavy media workloads |
| **P2** | **#58** LAN / VPN authentication & TLS/HTTPS | Security | Needed before exposing multi-modality APIs beyond loopback |
| **P2** | Benchmark compaction, KV prefix sharing, reports & `metrics --summary` | Benchmarks & Metrics | Keeps long runs lightweight and speeds up cross-engine analysis |
| **P3** | **#70** 3D Gaussian Splat generation (`Idol`, open ROCm) | Media Engines | Reuses the shared ROCm media base from `#69` with AITER/SageAttention + multi-worker R9700 batching |
| **P3** | **#33** Unified web dashboard & Prometheus endpoint | Observability | Live cross-engine telemetry once LLM + media metrics schemas settle |
| **P3** | **#41** Signed commits, Radiance spec metrics, systemd/Quadlet | Ops & Stability | Hardening and background service ergonomics |
| **P4** | **#32** Optional local desktop GUI | UI | Built cleanly on top of `#71` (`--json`) and `#33` |
| **P4** | `v1.0.0` stabilization | Release | Freeze CLI flags, Parquet schema, and `models-config.yaml` v1 schema |

### CLI & Developer Experience
- [ ] **`[P1]` CLI overhaul (#71)**: clearer `<action> [engine] [model] [options]` help grammar & grouped commands, unified hardware/GPU flags, fast dynamic Bash/Zsh/Fish tab-completion (engine-filtered models & live-probed host hardware), `llama-handler(1)` manpage, collision-safe `lha` alias, typo suggestions, `--dry-run`, and `--json` output.
- [ ] **`[P2]` Cross-platform dependency checker & installer (#73)**: standalone `$SYSTEM`-aware (`WSL2`, `debian`, `ubuntu`, `redhat`, `fedora`, `opensuse`, `arch`, `omarchy`, `cachyos`, `macos`) dependency script with version compatibility checks, native-repo primary + fallback (`uv tool`/`curl` lowest) install sources, `llama-handler check requirements` / `install requirements` commands, and per-command preflight checks offering guided section installation.

### Engines & Media Modalities
- [ ] **`[P1]` Paiton engine support (#66)**: add `paiton` target (Podman + Docker) using prebuilt per-model GHCR images (assumed present locally; no image building/inlining), supporting vLLM OpenAI LLMs/VLMs (`kind: llm`), media HTTP/Web UI servers (`kind: server`), and one-shot GPU-exclusive CLI jobs (`kind: job`), unified weight/cache storage under `paths.hf_cache`, vLLM `/metrics` idle checks, and consolidated Parquet metrics + benchmark harness integration.
- [ ] **`[P2]` Open-source image generation (#68)**: add lean `sd-vulkan` / `sd-rocm` targets (`stable-diffusion.cpp` `sd-server`, ~1.5–3.5 GB image, OpenAI `/v1/images/generations` + Web UI) with `FLUX.2 klein 4B` (GGUF/safetensors) as reference, plus optional shared ROCm/AITER fallback and `models-config.yaml` integration.
- [ ] **`[P2]` Open-source video + audio generation (#69)**: add shared open-source ROCm headless ComfyUI/media target (`video-rocm` with AITER/SageAttention, pinned-RAM text-encoder offload, and persistent compile caches) with `MiniMax H3 Ref2VA` (`.mp4` video + 32 kHz stereo audio) as reference, plus `sd-server` for GGML-supported video (`Wan2.2`/`LTX`).
- [ ] **`[P3]` Open-source 3D Gaussian Splat generation (#70)**: add warm HTTP `3d-rocm` target reusing the shared ROCm media base with `Idol` (`speridlabs/idol` → `.ply`/`.spz`) as reference, replacing generic ROCm SDPA with AITER/SageAttention + `torch.compile` + seeded MIOpen cache and supporting multi-worker/batched execution on 32 GB R9700.

### Benchmark Harness & Evaluation
- [ ] **`[P1]` Live benchmark sweeps (`p4` / `p6`)**: complete full `code` (RDFLib) + arXiv `text` (Stiglitz) live runs across `llama.cpp`, `Radiance`, and `Paiton` and compare throughput, latency, context growth, and referee scores.
- [ ] **`[P2]` Transcript size compaction**: filter or compact streaming `message_update` / `tool_execution_update` deltas in `transcript.jsonl` (currently reaches ~700 MB on hour-long runs) while keeping full `tool_execution_end` / `message_end` handoff fidelity.
- [ ] **`[P2]` Subagent KV prefix sharing / context handoff**: optional shared static prefix or parent-session fork for parallel workers (keeping reviewers fresh-context) to maximize KV cache reuse at higher concurrency (`p6`).
- [ ] **`[P2]` Benchmark comparison report**: lightweight DuckDB / Python script summarizing `<metrics-dir>/benchmark/*.parquet` + `run-summary-*.json` side-by-side across engines and config sets.

### Metrics, Dashboard & UI
- [ ] **`[P2]` Quick CLI metrics summary**: optional `llama-handler metrics --summary` table (decode/prefill tok/s, TTFT, solo vs parallel, error rate) without writing custom SQL.
- [ ] **`[P3]` Unified web dashboard & Prometheus endpoint (#33)**: live inference dashboard and Prometheus metrics exporter (evaluate container inlining vs. sidecar/host exporter).
- [ ] **`[P3]` Radiance per-request speculative metrics**: populate `draft_tokens_generated` / `draft_tokens_accepted` once exposed per request in Radiance logs or `/metrics`.
- [ ] **`[P4]` Optional local desktop GUI (#32)**: lightweight desktop GUI frontend on top of `llama-handler`.

### Security, Operations & Stability
- [ ] **`[P2]` LAN & remote/VPN authentication and TLS/HTTPS (#58)**: proper auth and TLS termination for non-loopback inference access.
- [ ] **`[P3]` Signed commits on `main` (#41)**: enforce SSH/GPG commit signing on `main` once local signing is configured.
- [ ] **`[P3]` systemd / Quadlet user units**: optional unit generation for rootless podman auto-start on boot.
- [ ] **`[P4]` `v1.0.0` stabilization**: freeze CLI flag names, Parquet schema, and `models-config.yaml` v1 schema once `#71`, `#66`, media targets, and live benchmark feedback are folded in.

## Shipped Milestones

### Unreleased (post-`v0.2.1`)
- [x] State-preserving `update` & latest version-tag pulling (#78): preserves running / stopped / not-created container state across `update` (without stopping sibling engines for non-running targets), idle-checks running targets before update, resolves & pulls the most recent version tag alongside floating `:latest` / channel tags via OCI Distribution v2 (deduplicated by digest), adds `--image` / `--start` / `--no-start`, and rewrites replayed Podman `CreateCommand` image refs and `run -d` ↔ `create`.
- [x] HF-only model downloads & strict cache resolution (#76): strict local `<hf_cache>/hub` resolution across Radiance (`/models/...`) and llama.cpp (`/root/.cache/huggingface/hub/...`, multi-shard GGUF completeness checks), read-only cache mounts + `HF_HUB_OFFLINE=1`, interactive missing-model prompt (background `hf` download + cached model/engine alternatives + graceful exit), deferred atomic config updates on download completion, `status` download visibility, and `config render` warn-and-omit (`--download-missing`).
- [x] arXiv working-paper `text` benchmark (#63): Quarto (`main.qmd` includes) / Pandoc + LuaLaTeX + `biblatex`/`biber` arXiv template (`Donald DUCK`, `McDuck University, Duckburg`), numbered & captioned tables (below, scaled/landscape), code listings, equations, styled Graphviz-to-PDF illustrations, `literature-researcher` (`bib/*.bib` with `annote` → `references.bib`) + compulsory `figure-reviewer` visual review loop, and `--vision`/`--offline` support.

### `v0.2.1` (2026-12-14)
- [x] Benchmark `--thinking` flag (default `high`) and fail-fast on engine-error turns.
- [x] Benchmark `--resume <dir|latest>` / `BENCH_RESUME` and `--resume-fresh-session` (skips completed tests, preserves workspaces/worktrees, repairs dangling `pi` session `toolCall`s, recovers original metrics `start_utc`).
- [x] Structured benchmark progress logging in `harness.log` / stdout (subagent role/task start & stop with verdicts/usage, `TASKS.md` diffs, key file updates, git commits) and post-subagent `TASKS.md` update reminders (`PI_BENCH_REMIND_TASKS=1`).
- [x] Context-ceiling compaction protection (auto-compaction re-enable + manual RPC `compact`), accurate `incomplete` status, working-directory workspaces (`./benchmark/<STAMP>/`), and interactive cleanup prompt on success.
- [x] Documentation refresh & removal of obsolete pre-v0.1 `docs/findings.md`.

### `v0.2.0` (2026-12-13)
- [x] Consolidated Parquet performance metrics (`llama-handler metrics`, incremental watermarks, `--full`, overlap concurrency, O(1) HF blob SHA-256, content-addressed config snapshots) (#14).
- [x] Configurable desktop VRAM headroom & host RAM reserves/caps with first-run TTY setup (`config memory`) (#29).
- [x] Port `TIME_WAIT` wait-out on fast engine switches & configurable `--health-timeout` (#30).
- [x] Modular `llama_handler.metrics` and `llama_handler.cli` packages (#43), 110-char Ruff `E501` enforcement (#44), expanded unit tests & docs (#31).
- [x] Persistent llama.cpp Web UI settings (`llama.webui`, `config import-webui`) (#35), isolated per-engine Web UI loopback origins (`open`/`ui`), and `--no-webui` toggle (#34).
- [x] `CHANGELOG.md`, SemVer policy, version-sync test, and release tag guard (#45).
- [x] Opt-in `pi-agent` benchmark harness (`tests/benchmark/`) with windowed Parquet metrics, deliverable exports, and fresh-context referee assessments (#46–#51).

### `v0.1.0` (2026-12-13)
- [x] Modular PEP 517 package (`uv`), Radiance fleet integration, `r9700` / `strix-halo` / `generic` hardware profiles, AUR `PKGBUILD`, and CI/release workflows (#28).
- [x] Container runtime auto-detection (`podman` preferred, `docker` fallback) (#13).
- [x] Detached Hugging Face downloads (`models add <owner/repo>`) (#15).
- [x] Fail-fast `/health` gates across `create`, `use`, `start`, `restart`, `update` (#3, #21).
- [x] Core CLI hardening: global flags anywhere, `shlex.split` `--extra`, `--restart`, per-backend seccomp & loopback default (`--lan` opt-in), generated `capabilities`, exact-ID model resolution (#1–#12).
