# Roadmap

Current release: **`v0.4.0`**.
Detailed release history: [CHANGELOG.md](../CHANGELOG.md).

## Current Status

Core CLI, engine management (`llama-rocm`, `llama-vulkan`, `radiance`), hardware profiles
(`r9700`, `strix-halo`, `generic`), VRAM/RAM reserves, dynamic CPU `performance` scaling,
Caddy TLS reverse proxy (`llama-paddock`), Hugging Face downloads, Web UI isolation
& persistence, consolidated Parquet metrics, supply-chain security/CI hardening, and the
opt-in `pi-agent` benchmark harness (including `--resume` with session repair) are
implemented and tested.

## Up Next

Relative priority legend: **`P1`** immediate/foundational → **`P2`** high → **`P3`** medium → **`P4`** later/stabilization.

### Priority Summary

| Priority | Item | Area | Rationale |
| --- | --- | --- | --- |
| **P1** | **#66** Paiton engine support (LLMs, media servers, jobs) | Engines | Immediate R9700 throughput unlock (Qwen4-35B-A3B) + vLLM `/metrics` & per-model container switching |
| **P1** | Live benchmark sweeps (`p4` / `p6`) | Benchmarks | Evaluate `llama.cpp`, `Radiance`, and `Paiton` on `code` + arXiv `text` benchmarks |
| **P2** | **#139** Native `--bind-host`, `llama-server --api-key`, HTTPS `http_client`, and NetBird/VPN docs | Security | Native engine/VPN networking items spun out after completing Epic `#58` |
| **P2** | **#138** Publish `llama-handler` to PyPI via Trusted Publishing (`uv`, `pipx`, `pip`, `pixi`) | Packaging | Cross-distro one-command install (`uv tool install llama-handler`) with PEP 740 attestations |
| **P2** | **#140** Make bundled Caddy TLS reverse proxy (`llama-paddock`) the default setup *(needs refinement)* | Security & UX | Guided first-run domain/TLS setup out of the box with opt-out for raw loopback |
| **P2** | **#126** Remote control over SSH | CLI & Ops | Seamless remote fleet control over SSH with saved host/credential profiles |
| **P2** | **#125** Optional decoupled Chat UI container on `llama-paddock` | UI & Proxy | Consistent chat UI across Radiance & `llama.cpp` without browser Service Worker collisions |
| **P2** | **#91** Container flag drift detection across upgrades | CLI & Ops | Warns when saved container flags drift from updated `llama-handler` defaults |
| **P2** | **#73 / #136** Cross-platform dependency checker (`#73`) & built-in `setup` onboarding (`#136`) | CLI & Ops | Automates prerequisites, `uv`/`pipx`/`pip`/`pixi`/AUR setup, host tuning, and completions |
| **P2** | **#82 / #83 / #84** STT/TTS runtimes, image modality awareness, and Docling HTTP runtime | Modalities | Extends `llama-handler` beyond text/VLM LLMs to speech, vision metadata, and document parsing |
| **P2** | **#68 / #69** Image (`FLUX.2 klein 4B`) & Video+Audio (`MiniMax H3`) generation | Media Engines | Lean `sd-server` + shared open-source ROCm/AITER/ComfyUI media base |
| **P2** | Benchmark compaction, KV prefix sharing, reports & `metrics --summary` | Benchmarks & Metrics | Keeps long runs lightweight and speeds up cross-engine analysis |
| **P3** | **#70** 3D Gaussian Splat generation (`Idol`, open ROCm) | Media Engines | Reuses the shared ROCm media base from `#69` |
| **P3** | **#33** Unified web dashboard & Prometheus endpoint | Observability | Live cross-engine telemetry once LLM + media metrics schemas settle |
| **P3** | **#41** Signed commits on `main` | Ops & Stability | Enforce SSH/GPG commit signing once configured locally |
| **P4** | **#32** Optional local desktop GUI & `v1.0.0` stabilization | UI & Release | Built cleanly on top of `--json` and `#33`; freeze v1 schemas |

### CLI, Remote Control & Operations
- [ ] **`[P2]` Remote control over SSH (#126)**: manage remote `llama-handler` GPU hosts with saved SSH profiles as if local.
- [ ] **`[P2]` Optional decoupled Chat UI container (#125)**: standalone chat frontend on `llama-paddock` backed by Caddy's unified `/v1` API.
- [ ] **`[P2]` Container flag drift detection (#91)**: detect and warn when existing containers were created with outdated flags after `llama-handler` upgrades.
- [ ] **`[P2]` Publish `llama-handler` to PyPI via Trusted Publishing (#138)**: OIDC release publishing for `uv tool install`, `pipx`, `pip`, and `pixi global install`.
- [ ] **`[P2]` Built-in `llama-handler setup` & host/completion onboarding (#136)**: installer-agnostic setup workflow (`uv`/`pipx`/`pip`/`pixi`/AUR declarative files) with automatic interactive TTY first-run hint.
- [ ] **`[P2]` Make bundled Caddy TLS reverse proxy the default setup (#140, `needs refinement`)**: prompt for hostname/domain during initial setup with clean opt-out.
- [ ] **`[P2]` Cross-platform dependency checker & installer (#73)**: standalone `$SYSTEM`-aware dependency script and `check`/`install requirements` commands.

### Engines & New Modalities
- [ ] **`[P1]` Paiton engine support (#66)**: prebuilt GHCR per-model images (`kind: llm|server|job`), unified `hf_cache`, vLLM `/metrics` idle checks, and metrics/benchmark integration.
- [ ] **`[P2]` Speech-to-text / text-to-speech (#82)**, **image modality awareness (#83)**, and **Docling document-parsing runtime & HTTP endpoint (#84)**.
- [ ] **`[P2]` Open-source image generation (#68)** (`sd-vulkan` / `sd-rocm`, `FLUX.2 klein 4B`) and **video + audio generation (#69)** (`MiniMax H3`, shared ROCm media base).
- [ ] **`[P3]` Open-source 3D Gaussian Splat generation (#70)** (`Idol` on shared ROCm media base).

### Benchmark Harness, Metrics & Security
- [ ] **`[P1]` Live benchmark sweeps (`p4` / `p6`)**, **`[P2]` transcript compaction**, **subagent KV prefix sharing**, **comparison reports**, and **`metrics --summary`**.
- [ ] **`[P2]` Native `--bind-host`, `llama-server --api-key`, HTTPS `http_client`, and NetBird/VPN docs (#139)**.
- [ ] **`[P3]` Unified web dashboard & Prometheus endpoint (#33)**, **Radiance per-request speculative metrics**, and **signed commits on `main` (#41)**.
- [ ] **`[P4]` Optional local desktop GUI (#32)** and **`v1.0.0` stabilization**.

## Shipped Milestones

### `v0.4.0` (2026-12-26)
- [x] **Caddy TLS reverse proxy & `llama-paddock` isolation** (Epic #58: #115–#118, #124, #133): `--network` / `LLAMA_HANDLER_NETWORK` / `network:` YAML support with loopback-only host publishing, first-class `llama-handler reverse-proxy` CLI (`init`, `start`, `stop`, `restart`, `status`, `export-ca`, `validate`, `verify`) with bundled pinned Caddy `2.11.9-alpine` assets (`src/llama_handler/reverse_proxy/assets/`), unified active-engine `/v1/*` route (Radiance preferred → `llama.cpp` fallback) + explicit `/radiance/*` and `/llamacpp/*` routes, Bearer auth (`401`), blocked admin/diagnostics (`403`), fail-fast `503 resource_unavailable`, public-only CA export, and strict-TLS verification.
- [x] **Supply-chain security & CI/CD hardening** (Epic #104: #106–#110): 40-char SHA-pinned GitHub Actions, `workflow_dispatch` + PR-cancelling `concurrency`, `uv sync --locked`, checksum-verified Trivy `0.74.0` scanning (`ci-tools.env`), `SECURITY.md`, Dependabot Conventional Commit prefixes, and SLSA provenance + CycloneDX SBOM release attestations.
- [x] **Contributor governance, release discipline & CLI polish** (Epic #105: #111–#114): `.editorconfig`, `CONTRIBUTING.md`, Commitizen (`.cz.toml`) + `commit-msg` hook + CI version metadata parity, dynamic README badges, release `python-matrix` gate, Variant A ISO-8601 `%cI` `--version` provenance, `$PATH` alias collision check, and bare `config`/`completion`/`reverse-proxy` exit-0 help.
- [x] **Dynamic CPU `performance` scaling & host tuning docs** (#100, #102): rootless `cpu_power.py` (`auto|on|off`, `powerprofilesctl` / `tuned-adm` / sysfs EPP) and documented one-time `RLIMIT_MEMLOCK=unlimited` + `tmpfiles.d` setup.
- [x] **Config & engine reliability fixes** (#85–#90, #98): YAML 1.2 `on`/`off` loader, atomic `0o644` writes + parent-directory `:ro` mounts for live Radiance `/admin/reload`, Strix Halo `all_vram` normalization, GGUF `general.architecture` audio exclusion, local `*mmproj*.gguf` resolution, and Radiance `host-pool-mib` budget warnings + Mistral 5 Nano config.
- [x] **Documentation architecture, setup guide & Python `>=3.12` floor** (#131, #135, #141): added `docs/setup.md`, `docs/reverse-proxy.md`, and `docs/architecture/` ADRs 001–003; grouped `README.md`; raised `requires-python` to `>=3.12` (CI/release Python 3.12/3.13/3.14) and cleared all EOL Python 3.10 lockfile forks (`filelock 4.1.0`).

### `v0.3.0` (2026-12-21)
- [x] CLI overhaul (#71): grouped `--help` with `<action> [engine] [model] [options]` grammar & examples, unified `--gpu`/`--device` selection, fast dynamic Bash/Zsh/Fish tab-completion (engine-filtered models & live-probed sysfs hardware), collision-safe guarded `lha` alias, `llama-handler(1)` manpage + PKGBUILD wiring, typo suggestions, `--dry-run`, `--json` on `status`/`capabilities`/`config show`, TTY/`NO_COLOR` styling, and `--version` commit provenance (`+N commits`, `--dirty`, release/commit date).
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
