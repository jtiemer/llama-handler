# Changelog

All notable changes to `llama-handler` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`0.x.y` while the CLI and
config schema evolve; `1.0.0` once declared stable).

## [Unreleased]

## [0.4.0] - 2026-12-26

### Added
- **Bundled Caddy TLS reverse proxy & `llama-paddock` isolation (Epic #58: #115–#118, #124, #133)**:
  - Added `--network` / `LLAMA_HANDLER_NETWORK` / `network:` YAML support with strict loopback-only host port publishing (`127.0.0.1:8080`) so remote clients cannot bypass TLS or authentication.
  - Added first-class `llama-handler reverse-proxy` CLI (`init`, `start`, `stop`, `restart`, `status`, `export-ca`, `validate`, `verify`) backed by `src/llama_handler/reverse_proxy/` and `importlib.resources` assets (`Caddyfile`, `caddy-llm.container`, `compose.yaml`, `proxy.env.example`) bundled directly in wheels and Arch packages.
  - Configured pinned `docker.io/library/caddy:2.11.9-alpine` with unified active-engine `/v1/*` routing (`lb_policy first`: Radiance preferred → `llama-rocm` fallback), explicit `/radiance/*` and `/llamacpp/*` routes, fail-closed Bearer auth (`401`), blocked `/radiance/admin/*` & `/radiance/diagnostics*` (`403`), fail-fast OpenAI-format `503 resource_unavailable` on stopped containers, public-only CA export (refusing private keys), and strict CA-verified TLS verification.
  - Integrated `reverse-proxy` into grouped CLI help, dynamic tab-completion (`REVERSE_PROXY_ACTION_FLAGS`), and `docs/man/llama-handler.1`.
- **Dynamic rootless CPU `performance` scaling (#100, #102)**:
  - Added `src/llama_handler/cpu_power.py` (`hardware.cpu_performance_mode: auto|on|off`) to automatically switch CPU governor/EPP to `performance` while managed containers run and restore the prior setting when all managed containers stop (supporting `powerprofilesctl`, `tuned-adm`, and `render`-writable sysfs via `systemd-tmpfiles`).
- **Radiance host-pool RAM budget checks & Mistral 5 Nano support (#86)**:
  - Added `host-pool-mib` budget validation against host RAM, cgroup `--memory` floor alignment with `radiance.memory.host-mib`, and `mistral-5-nano` configuration support.
- **Contributor governance, Commitizen & CLI polish (Epic #105: #111–#114)**:
  - Added `.editorconfig`, `CONTRIBUTING.md`, `.cz.toml` + `commit-msg` hook, CI version metadata parity check, dynamic `README.md` badge bar, `release.yml` `python-matrix` gate, Variant A ISO-8601 `%cI` `--version` provenance, `$PATH` alias collision detection (`find_path_alias_collision`), and exit-0 bare help for `config`, `completion`, and `reverse-proxy`.
- **Documentation architecture & setup guide (#131, #135)**:
  - Created `docs/setup.md`, `docs/reverse-proxy.md`, and `docs/architecture/` (`overview.md` + ADRs 001–003), grouped `README.md`, and deduplicated `docs/compatibility.md` and `docs/usage.md`.

### Changed
- **Minimum Python version raised to `>=3.12` (#141)**: Dropped EOL Python 3.10, updated CI/release matrices to Python `3.12` / `3.13` / `3.14`, modernized `timezone.utc` → `datetime.UTC`, and re-locked `uv.lock` with zero Python-version forks (clearing all 44 transitive `filelock 4.1.0` Dependabot alerts).
- **Parent-directory read-only mounts for generated configs (#98)**: Mounted `~/.config/llama-handler/generated` as `:ro` instead of individual files so atomic `os.replace()` writes are immediately visible to live Radiance `/admin/reload` without container restarts.

### Fixed
- **YAML 1.2 `on`/`off` loader (#85)**: Preserved unquoted `on`/`off` strings for Radiance configs instead of YAML 1.1 boolean coercion.
- **Non-root container config permissions (#88)**: Rendered generated config files atomically with mode `0o644`.
- **Strix Halo Radiance placement override (#87)**: Normalized legacy `vram` / `expert_tiered` placement overrides cleanly to `all_vram`.
- **Local `mmproj` GGUF resolution & audio arch filtering (#89, #90)**: Resolved cached `*mmproj*.gguf` paths in `presets.ini` and inspected GGUF `general.architecture` in `config scan` to exclude non-LLM audio architectures.

### Security
- **Supply-chain security & CI/CD hardening (Epic #104: #106–#110)**:
  - Pinned all GitHub Actions across `ci.yml` and `release.yml` to immutable 40-char commit SHAs with least-privilege permissions, `workflow_dispatch`, PR-cancelling `concurrency`, and `uv sync --locked`.
  - Added checksum-verified Trivy (`ci-tools.env`) vulnerability & misconfig scanning in CI, `SECURITY.md`, Dependabot Conventional Commit prefixes, and SLSA build provenance + CycloneDX SBOM attestations on tagged releases.

## [0.3.0] - 2026-12-21

### Added
- **CLI overhaul: grouped `--help`, dynamic shell completion, manpage, `lha` alias, and `--version` provenance (#71)**:
  - Reorganized `llama-handler --help` with canonical `<action> [engine] [model] [options]` grammar, concrete `lha` examples at top, and role-grouped commands (`Engine lifecycle`, `Model control`, `Inspection & telemetry`, `Config & shell`), plus `help [cmd [subcmd]]`, `version [--json]`, and clean help output on bare `llama-handler`.
  - Added optional positional `[model]` loading on `use`, `start`, `restart`, and `create`, plus unified `--gpu` / `--device` selection across all engines (`ROCR_VISIBLE_DEVICES`, `GGML_VK_VISIBLE_DEVICES`, CPU-only `--n-gpu-layers 0`, and Strix Halo `apu`).
  - Added fast dynamic tab-completion (`llama-handler completion bash|zsh|fish|install` + ultra-fast `_complete` fast-path bypassing `jinja2`/`pyarrow`) with engine-filtered model completion, live sysfs-probed hardware completion, and collision-safe guarded `lha` shell alias.
  - Added Unix manpage `docs/man/llama-handler.1` and wired manpage + Bash/Zsh/Fish system completions into `packaging/aur/PKGBUILD` (with drift-guard unit test).
  - Added `"Did you mean …?"` typo suggestions for commands, targets, and models; `--dry-run` on `create`/`use`/`start`/`restart`/`update`; `--json` on `status`, `capabilities`, and `config show`; and TTY/`NO_COLOR`-aware terminal styling (`src/llama_handler/cli/style.py`).
  - Upgraded `--version` (`src/llama_handler/version.py` + `hatch_build.py`) to report commit hash, release/commit date, explicit `+N commits` distance past last release, and `--dirty` when working tree has uncommitted changes (baked at wheel/AUR build time for non-git installs).
- **State-preserving `update` & latest version-tag pulling (#78)**:
  - `llama-handler update <target>` now preserves prior container state instead of unconditionally
    starting the updated container or stopping sibling engines: stopped containers are recreated
    in stopped state (`<runtime> create`), non-existent targets only pull the image, and running
    targets are idle-checked first (refused if busy unless `--force`), recreated, started, and
    health-gated. Added `--start`, `--no-start`, and `--image` flags.
  - Added OCI Distribution v2 tag discovery (`src/llama_handler/images.py`) so floating tags
    (`:latest`, `:server-rocm`, `:server-vulkan`) also resolve and pull their most recent matching
    version tag (`vX.Y.Z`, `server-rocm-bNNNN`, `server-vulkan-bNNNN`), deduplicated by digest,
    with before/after digest reporting, no-op skip when already up to date, and graceful fallback
    when registry tag listing is unavailable.
  - Podman `CreateCommand` replay now updates the image reference and converts `run -d` ↔ `create`
    cleanly without requiring `--reset-args` just to switch tags or preserve stopped state.
- **HF-only model downloads & guided missing-model workflow (#76)**:
  - All Radiance and llama.cpp models are resolved strictly from `<hf_cache>/hub` and downloaded
    solely via the `hf` CLI (`hf download --cache-dir <hf_cache>/hub`); containers mount the HF
    cache read-only (`:ro`) with `HF_HUB_OFFLINE=1` so neither engine can download weights
    internally.
  - Added managed background `hf` downloads (`start_managed_hf_download` / detached worker) with
    active-job deduplication, `status` visibility, and atomic deferred updates of `presets.ini` and
    `radiance.yaml` only once a download finishes with exit code `0` (failed downloads leave
    generated configs untouched, and container `start`/`stop`/`restart` remain usable while
    downloads run).
  - Interactive missing-model flow on `use`, `start`, `create`, and `load`: warns when a model is
    absent from `<hf_cache>/hub`, offers starting a background `hf` download, and—regardless of
    that answer—offers starting/loading an available cached model or engine (or exits gracefully
    if declined). Added `--download-missing` and `--no-download` flags, plus warn-and-omit default
    behavior on `config render` with optional `--download-missing`.
- **arXiv working-paper `text` benchmark (#63)**: upgraded `tests/benchmark/` with a standard
  arXiv-style LaTeX template (`pipeline/arxiv.tex`, author `Donald DUCK`, `McDuck University,
  Duckburg`, current date, domain-matched arXiv category) using UTF-8 `biblatex` + `biber` and
  Quarto (`main.qmd` `{{< include >}}` chapters) with automatic Pandoc + LuaLaTeX + Biber fallback;
  supports numbered/captioned tables (captions below, auto-scaled + `::: {.landscape}`), code
  listings, equations, and directly authored Graphviz `.dot` diagrams compiled with seeded academic
  styling (`pipeline/build.py diagrams`/`sync-bib`/`pdf`). Added `literature-researcher` (`bib/*.bib`
  with `annote` summaries feeding `references.bib` + `TASKS.md` connection notes), compulsory
  `figure-reviewer` visual review loop for Graphviz diagrams, multimodal vision detection /
  `--vision` (`"input": ["text", "image"]`), and online scholarly lookup for `text` (`--offline`
  override).

### Fixed
- **Prevented engine-internal model downloads (#76)**: removed the raw HF `owner/repo` fallback in
  `resolve_hf_model_path()` / `radiance.yaml`, and resolved llama.cpp `hf-repo` / `hf-file` /
  `hf-repo-draft` entries (including multi-shard GGUF completeness verification) to local
  `/root/.cache/huggingface/hub/...` `model` paths in `presets.ini` instead of emitting `hf-repo`.

## [0.2.1] - 2026-12-14

### Added
- **pi-agent benchmark harness (working-directory workspaces & interactive cleanup)**: default
  workspace root moved from `/tmp/lh-bench` to `<output-dir or cwd>/benchmark/<STAMP>/` (already
  gitignored via `/benchmark/`). On successful interactive completion, prompts to delete the
  working `<STAMP>/` folder while keeping exported `<TIMESTAMP>-{text,coding}/` deliverables and
  metrics (`--clean` deletes automatically; `--keep-workspace` / `--no-clean` skips prompting).
- **pi-agent benchmark harness (`--resume` / `BENCH_RESUME`)**: resume interrupted benchmark runs
  from an existing run directory or `--resume latest`; skips already-completed tests in
  `run-summary.json`, preserves existing git workspaces/worktrees/branches, locates and repairs
  interrupted `pi` sessions (stripping truncated lines and closing dangling `toolCall`s with
  synthetic error `toolResult`s before passing `--session`, with `--resume-fresh-session` opt-out),
  recovers the original `start_utc` for windowed Parquet metrics, and persists initial
  `run-summary.json` at run startup.
- **pi-agent benchmark harness (structured progress logging)**: `harness.log` and stdout now emit
  real-time single-line milestones from RPC tool events — subagent role + task title on start/stop
  (with verdict, turns, context tokens, and duration), `TASKS.md` diff summaries (`+done` /
  `+blocked`), key workspace file updates (`handoff/`, `chapters/`, `main.md`, `review.pdf`,
  `BENCHMARK_SUMMARY.md`), and `git commit`/`git merge` commits.
- **pi-agent benchmark harness (frequent `TASKS.md` updates)**: tightened `AGENTS.md` and turn
  prompts to require updating `TASKS.md` after every completed task/subtask/subagent/merge, and
  patched `subagent_ext` (`PI_BENCH_REMIND_TASKS=1`) to append a one-line `TASKS.md` update
  reminder to every completed `subagent` tool result while keeping `TASKS.md` strictly
  single-writer.

### Fixed
- **pi-agent benchmark harness (context-ceiling compaction & incomplete status)**: re-enables
  auto-compaction once `--min-context` (or 85% of the model context window) is reached and triggers
  manual RPC `compact` at ≥90% or on `stopReason=length`, preventing sessions from stalling at the
  200k ceiling. Tests that exhaust turns with open unblocked tasks, missing `BENCHMARK_SUMMARY.md`,
  or (for `text`) missing `review.pdf` are now marked `incomplete` (exit code `1`, resumable via
  `--resume`) instead of `ok`.
- **pi-agent benchmark harness**: passes `--thinking` to pi explicitly (default `high`, override
  via `--thinking` / `BENCH_THINKING`); pi's own default thinking level `medium` is rejected with
  HTTP 400 by engine chat templates that do not implement it (e.g. Radiance's Qwen4 template
  accepts `none`, `minimal`, `low`, `high`, `xhigh`), which previously made every benchmark turn
  fail before any inference. Turns that end with an engine error now fail the test and stop the
  turn loop immediately instead of burning all remaining turns on empty continuations.

## [0.2.0] - 2026-12-13

### Added
- **Consolidated Parquet performance metrics** (`llama-handler metrics`): parses `llama.cpp`
  (`llama-rocm`, `llama-vulkan`) and `Radiance` container logs into strongly typed Apache Parquet
  files with incremental watermarks, `--full` dumps, exact overlapping-request concurrency analysis,
  canonical HF model URIs + O(1) blob SHA-256 identity, and content-addressed YAML config snapshots
  (#14).
- **Configurable VRAM & host RAM reserves** (`config memory`, interactive first-run setup): persists
  `min_vram_free_mib`, `min_ram_free_mib`, and `max_llm_ram_mib` under `hardware:` and enforces them
  across Radiance, llama.cpp (`fit-target`, `--models-memory-margin`), and container `--memory`
  limits (#29).
- **Persistent llama.cpp Web UI settings**: supports `llama.webui:` in `models-config.yaml`
  (rendered to `llama-webui.json` and mounted via `--webui-config-file`) plus
  `llama-handler config import-webui <file.json>` (#35).
- **Isolated Web UI loopback origins & `--no-webui` toggle**: `llama-handler open` (alias `ui`,
  `--print`) opens `llama.cpp` on `http://127.0.0.1:<port>/` and `Radiance` on
  `http://localhost:<port>/` to prevent stale browser caches / Service Workers from hijacking across
  engine switches; adds `--no-webui` CLI flag and `llama.no_webui: true` config option (#34).
- **Opt-in pi-agent benchmark harness** (`tests/benchmark/`, `docs/benchmark.md`): headless RPC
  driver for repo-agnostic `code` and paper-agnostic `text` benchmarks with windowed Parquet
  metrics, deliverable exports under `benchmark/<TIMESTAMP>-{text,coding}/`, raw handoff logs, and
  fresh-context read-only referee assessments (#46–#50).
- **Versioning & release hygiene**: `CHANGELOG.md`, documented SemVer policy, version-sync unit
  test, and tag-to-package version verification in the release workflow (#45).

### Changed
- **Package modularization**: split monolithic `metrics.py` into `llama_handler.metrics` package
  (`records`, `identity`, `containers`, `redact`, `llama_logs`, `radiance_logs`, `parquet`) and
  `cli.py` into `llama_handler.cli` package (`main`, `helpers`, `containers`, `models`,
  `config_cmd`, `metrics_cmd`, `hardware_cmd`) preserving all public entry points (#43).
- **Strict 110-char line length**: dropped the `E501` Ruff ignore and wrapped all prose/fixture
  lines across `src/` and `tests/` (#44).
- **Documentation & test coverage**: expanded unit test suite and brought all docs to full terse
  coverage (#31).

### Fixed
- **Port `TIME_WAIT` bind race & health-gate timeout**: waits cleanly through kernel TCP
  `TIME_WAIT` on fast engine switches, fails fast on active port listeners, and adds configurable
  `--health-timeout` / `LLAMA_HANDLER_HEALTH_TIMEOUT` (#30).
- **CI & Arch packaging**: added SHA-256 Git object format support and `podman` dependency checks
  in CI and release workflows.

## [0.1.0] - 2026-12-13

### Added
- Modular PEP 517 Python package (`src/llama_handler/`, `pyproject.toml`, `uv`) with AUR
  `PKGBUILD` and automated multi-artifact GitHub Release workflow (#28).
- Multi-engine management across `llama-rocm`, `llama-vulkan`, and `radiance` (ROCm fleet) driven
  by a single master YAML (`~/.config/llama-handler/models-config.yaml`) with Jinja2-rendered
  `presets.ini` (mtime-guarded) and `radiance.yaml` (#28).
- Automatic AMD hardware profile detection (`r9700`, `strix-halo`, `generic`) with Strix Halo
  unified-memory ROCm tuning (#28).
- Automatic container runtime detection (`podman` preferred, `docker` fallback) (#13).
- Detached Hugging Face Hub model downloads via `llama-handler models add <owner/repo>` (#15).
- Health-gated `create`, `use`, `start`, `restart`, and `update` with fast failure + log tail on
  container exit (#3, #21).
- Generated `capabilities` overview from argparse, loopback-first security defaults with explicit
  `--lan` opt-in, global flags accepted before or after subcommands, `logs`/`restart`/`remove`, and
  F1–F13 hardening fixes (#1–#12).
