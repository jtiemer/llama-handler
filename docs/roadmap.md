# Roadmap

Current release: **`v0.2.1`**.
Detailed release history: [CHANGELOG.md](../CHANGELOG.md).

## Current Status

Core CLI, engine management (`llama-rocm`, `llama-vulkan`, `radiance`), hardware profiles
(`r9700`, `strix-halo`, `generic`), VRAM/RAM reserves, Hugging Face downloads, Web UI isolation
& persistence, consolidated Parquet metrics, and the opt-in `pi-agent` benchmark harness
(including `--resume` with session repair) are implemented and tested.

## Up Next

### Engines & Runtimes
- [ ] **Paiton engine support (#66)**: add `paiton` target (Podman + Docker) using prebuilt per-model GHCR images (assumed present locally; no image building/inlining), supporting vLLM OpenAI LLMs/VLMs (`kind: llm`), media HTTP/Web UI servers (`kind: server`), and one-shot GPU-exclusive CLI jobs (`kind: job`), unified weight/cache storage under `paths.hf_cache`, vLLM `/metrics` idle checks, and consolidated Parquet metrics + benchmark harness integration.

### Benchmark Harness & Evaluation
- [ ] **Live benchmark sweeps (`p4` / `p6`)**: complete full `code` (RDFLib) + `text` (Stiglitz) live runs across Radiance and llama.cpp and compare throughput, latency, context growth, and referee scores.
- [ ] **Transcript size compaction**: filter or compact streaming `message_update` / `tool_execution_update` deltas in `transcript.jsonl` (currently reaches ~700 MB on hour-long runs) while keeping full `tool_execution_end` / `message_end` handoff fidelity.
- [ ] **Subagent KV prefix sharing / context handoff**: optional shared static prefix or parent-session fork for parallel workers (keeping reviewers fresh-context) to maximize KV cache reuse at higher concurrency (`p6`).
- [ ] **Benchmark comparison report**: lightweight DuckDB / Python script summarizing `<metrics-dir>/benchmark/*.parquet` + `run-summary-*.json` side-by-side across engines and config sets.

### Metrics, Dashboard & UI
- [ ] **Unified web dashboard & Prometheus endpoint (#33)**: live inference dashboard and Prometheus metrics exporter (evaluate container inlining vs. sidecar/host exporter).
- [ ] **Optional local desktop GUI (#32)**: lightweight desktop GUI frontend on top of `llama-handler`.
- [ ] **Quick CLI metrics summary**: optional `llama-handler metrics --summary` table (decode/prefill tok/s, TTFT, solo vs parallel, error rate) without writing custom SQL.
- [ ] **Radiance per-request speculative metrics**: populate `draft_tokens_generated` / `draft_tokens_accepted` once exposed per request in Radiance logs or `/metrics`.

### Security, Operations & Stability
- [ ] **LAN & remote/VPN authentication and TLS/HTTPS (#58)**: proper auth and TLS termination for non-loopback inference access.
- [ ] **Signed commits on `main` (#41)**: enforce SSH/GPG commit signing on `main` once local signing is configured.
- [ ] **systemd / Quadlet user units**: optional unit generation for rootless podman auto-start on boot.
- [ ] **`v1.0.0` stabilization**: freeze CLI flag names, Parquet schema, and `models-config.yaml` v1 schema once live benchmark feedback is folded in.

## Shipped Milestones

### Unreleased (post-`v0.2.1`)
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
