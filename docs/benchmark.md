# Benchmark Harness (`tests/benchmark/`)

Opt-in end-to-end benchmark harness that drives **[pi-agent](https://github.com/earendil-works/pi)** (`pi`) headlessly in RPC mode against a locally running `llama-handler` engine (`Radiance` or `llama.cpp`) and captures exact wall-clock Parquet inference metrics alongside workspace/process checks.

> The harness lives under `tests/benchmark/` and is **not** part of the distributed `llama_handler` package. It imports from `llama_handler` without modifying `src/`.

## Overview

For each configured **config set** (currently `p4`: max 4 concurrent subagents, 8 tasks per parallel dispatch), the harness runs two autonomous multi-turn missions in sequence:

1. **`code` — Senior-developer repository improvement** (repo-agnostic; default: [RDFLib/rdflib](https://github.com/RDFLib/rdflib) pinned to release `7.6.0`).
   - Analyzes the repo and runs the baseline test suite.
   - Maintains a structured `TASKS.md` (≥8 concrete TODOs with disjoint owned file areas).
   - Dispatches parallel `worker` subagents (capped at config parallelism), each in its own git worktree with a completed handoff document (`handoff/HANDOFF_TEMPLATE.md`).
   - Runs a fresh-context adversarial `reviewer` subagent on every task result (`APPROVED` / `REWORK`, up to 3 rework attempts before marking `(BLOCKED)`).
   - Merges approved work into `bench/integration`, keeping the test suite green after every merge, and writes `BENCHMARK_SUMMARY.md`.
2. **`text` — arXiv working-paper review & PDF build** (paper-agnostic; default path: `tests/benchmark/stiglitz-rethinking-macro-what-failed-and-how-to-fix-it.pdf`, untracked via `.gitignore`).
   - Extracts `paper.txt` via `pdftotext`, selects the paper's arXiv category, and plans a multi-phase dependency graph in `TASKS.md` (fixed persona: `Donald DUCK`, `McDuck University, Duckburg`, current date).
   - Dispatches parallel `literature-researcher` subagents querying scholarly databases (OpenAlex, Crossref, Semantic Scholar, arXiv API, Google Scholar) to write validated UTF-8 BibLaTeX fragments (`bib/*.bib` with `annote` source summaries) → merged via `python3 pipeline/build.py sync-bib` into `references.bib` + paper-connection notes on chapter tasks in `TASKS.md`.
   - Dispatches parallel `chapter-writer` subagents drafting `chapters/*.qmd` (Abstract + standard academic structure, BibTeX `[@key]` citations, numbered tables with captions below + landscape/scaled wide tables, equations, code blocks/listings, and styled Graphviz `figures/*.dot` diagrams), followed by adversarial `chapter-reviewer` reviews AND a **compulsory visual Graphviz review loop** (`figure-reviewer` inspecting compiled `figures/*.pdf`/`*.png` + layout metrics).
   - Merges approved work, runs parallel `style-editor` passes + serial flow pass, stitches `main.qmd` (`{{< include chapters/... >}}`), and compiles `review.pdf` via `python3 pipeline/build.py pdf` (Quarto → LuaLaTeX + `biblatex`/`biber`, or Pandoc + LuaLaTeX + Biber fallback using the identical seeded `pipeline/arxiv.tex` template).

## Prerequisites

- **Live inference server** on `http://127.0.0.1:8080` (or `--base-url`), e.g. `llama-handler use radiance` (supports `RADIANCE_API_KEY` when auth is enabled).
- **`pi`** (`earendil-works/pi`) on `PATH` (or `--pi-bin` / `PI_BIN`) for live runs. Plumbing/smoke runs use `--stub-pi` and require no `pi` binary or running model.
- **`git`** and **`uv`** (for `code` Python `.venv` creation).
- **arXiv PDF & diagram toolchain** (for `text`): `lualatex`, `biber` + `biblatex` (`texlive-core`, `texlive-bibtexextra`, `texlive-latexrecommended`, `texlive-latexextra`, `biber`), `dot` (`graphviz`), `pdftotext`/`pdfinfo`/`pdftoppm` (`poppler`), plus **`quarto`** (preferred) or **`pandoc`** (automatic fallback using the identical `pipeline/arxiv.tex` template).
- **`pyarrow`** (optional extra `.[metrics]`) for windowed Parquet metrics collection.
- **Paper PDF** (for `text`): place the PDF at the default path or pass `--paper /path/to/paper.pdf` (PDFs are excluded by `.gitignore` and never committed).

## Quickstart

### Standalone CLI

```sh
# Full live run (all config sets, code then text)
uv run python tests/benchmark/run_benchmark.py

# Run one test or override repo / paper / context target
uv run python tests/benchmark/run_benchmark.py --test code --repo https://github.com/RDFLib/rdflib.git --repo-ref 7.6.0
uv run python tests/benchmark/run_benchmark.py --test text --paper /path/to/paper.pdf --min-context 150000

# Resume an interrupted run (specific directory or newest under --workspace-root)
uv run python tests/benchmark/run_benchmark.py --resume /tmp/lh-bench/20261213T214231Z
uv run python tests/benchmark/run_benchmark.py --resume latest

# Offline plumbing smoke run using the Python RPC stub
uv run python tests/benchmark/run_benchmark.py --stub-pi --skip-venv --skip-metrics --shallow 1 --max-turns 5 --clean

# Pre-flight self-tests
uv run python tests/benchmark/run_benchmark.py --metrics-selftest   # last-hour window against live container
uv run python tests/benchmark/run_benchmark.py --pdf-selftest       # pandoc + lualatex + KOMA scrartcl build
```

### Pytest Integration

Fast offline unit tests in [`tests/test_benchmark.py`](../tests/test_benchmark.py) run unconditionally during `uv run pytest`. End-to-end benchmark tests are opt-in via `LLAMA_HANDLER_BENCH`:

| Command | Runs |
|---|---|
| `uv run pytest` | Fast offline unit tests (end-to-end tests skipped) |
| `LLAMA_HANDLER_BENCH=1 uv run pytest tests/test_benchmark.py` | Unit tests + offline stub-pi smoke test (`test_benchmark_harness_smoke`) |
| `LLAMA_HANDLER_BENCH=live uv run pytest tests/test_benchmark.py` | Above + full live run (`test_benchmark_live`, requires `pi` and live engine) |

## CLI Flags & Environment Variables

| CLI Flag | Env Var | Default | Description |
|---|---|---|---|
| `--test {code,text} [...]` | — | `code text` | Tests to run in sequence |
| `--config-set NAME [...]` | — | all (`p4`) | Config set(s) from `config.py::CONFIG_SETS` |
| `--pi-bin PATH` | `PI_BIN` | `pi` | `pi` executable path |
| `--base-url URL` | `BENCH_BASE_URL` | `http://127.0.0.1:8080` | Engine API base URL |
| `--model ID` | `BENCH_MODEL` | *(auto via `/v1/models`)* | Served model ID override |
| `--thinking LEVEL` | `BENCH_THINKING` | `high` | pi thinking/reasoning level (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`); the engine's chat template must accept the level |
| `--repo URL` | — | `https://github.com/RDFLib/rdflib.git` | Git URL or local path for `code` test |
| `--repo-ref REF` | `BENCH_REPO_REF` | `7.6.0` | Branch or tag checked out for `code` test |
| `--test-cmd CMD` | `BENCH_TEST_CMD` | `.venv/bin/python -m pytest` | Suite command for `code` test (relative `.venv/...` auto-resolved to absolute path for subagent worktrees) |
| `--shallow N` | — | *(full clone)* | Shallow clone depth (`>= 1`, for smoke runs) |
| `--paper PATH` | — | `tests/benchmark/stiglitz-...pdf` | Source PDF for `text` test |
| `--workspace-root PATH` | `BENCH_WORKSPACE` | `<output-dir or cwd>/benchmark` | Root directory for live run workspaces (`<STAMP>/`) |
| `--output-dir PATH` | `BENCH_OUTPUT_DIR` | *(caller cwd)* | Base directory where `benchmark/<TIMESTAMP>-{text,coding}/` artifact folders (and default `<STAMP>/` workspaces) live |
| `--metrics-dir PATH` | `BENCH_METRICS_DIR` | `llama-handler` default | Output root for `benchmark/` Parquet & summaries |
| `--min-context TOKENS` | `BENCH_MIN_CONTEXT` | `150000` | Target context growth threshold monitored per test |
| `--max-turns N` | — | `12` | Max RPC turns per test (`>= 1`) |
| `--turn-timeout SEC` | — | `14400` (4h) | Per-turn settle timeout in seconds (`> 0`) |
| `--python-version VER` | — | `3.14` | Python version passed to `uv venv` |
| `--stub-pi` | — | off | Use `tests/benchmark/stub_pi.py` instead of real `pi` |
| `--skip-venv` | — | off | Skip `.venv` + dependency install in `code` setup |
| `--skip-metrics` | — | off | Skip windowed Parquet metrics collection |
| `--skip-referee` | — | off | Skip the post-run fresh-context referee assessment |
| `--metrics-selftest` | — | off | Collect a bounded last-hour metrics window and exit |
| `--pdf-selftest` | — | off | Run minimal arXiv PDF + `biblatex`/`biber` + Graphviz build and exit |
| `--vision` / `--no-vision` | `BENCH_VISION` | *(auto-detect)* | Enable/disable `"image"` modality in `models.json` for visual Graphviz diagram inspection |
| `--offline` | `BENCH_OFFLINE` | off (`text`) / on (`code`) | Force `--offline` even on the `text` benchmark (disables online scholarly lookup) |
| `--clean` | — | off | Delete run workspace automatically after finishing (exported artifacts & summary kept) |
| `--keep-workspace` / `--no-clean` | — | off | Keep run workspace without prompting for cleanup on success |
| `--resume PATH\|latest` | `BENCH_RESUME` | *(off)* | Resume an interrupted run directory (or `latest` under `--workspace-root`): skips completed tests, preserves workspaces/worktrees, repairs and continues the `pi` session |
| `--resume-fresh-session` | — | off | With `--resume`, preserve existing workspace/git state but start a fresh `pi` session |
| `--quiet` | — | off | Suppress per-event progress output |

Additional env vars:
- `RADIANCE_API_KEY` — forwarded as Bearer token to `/v1/models` / `/props` and written to `<agent-dir>/models.json` (`0o600`) when set.
- `BENCH_STUB_DEFER_SUMMARY=1` — tells `stub_pi.py` to withhold `BENCHMARK_SUMMARY.md` until prompt 5 so smoke runs exercise `verify` and `finalize` phases.

## Architecture & Mechanics

### Module Layout (`tests/benchmark/`)

| File | Responsibility |
|---|---|
| [`config.py`](../tests/benchmark/config.py) | `ConfigSet`, `CONFIG_SETS`, `BenchmarkOptions.from_env()`, `repo_name_from_url()` |
| [`prompts.py`](../tests/benchmark/prompts.py) | `AGENTS.md` (code & arXiv review), `TASKS.md` stubs, `HANDOFF_TEMPLATE`, `AGENT_DEFS` (`worker`, `reviewer`, `literature-researcher`, `chapter-writer`, `chapter-reviewer`, `figure-reviewer`, `style-editor`), turn-phase prompts |
| [`pi_runner.py`](../tests/benchmark/pi_runner.py) | Live engine detection (`detect_engine`), deterministic `<agent-dir>` setup, `PiRpcClient` JSONL RPC driver, context-token polling, auto-compaction toggle |
| [`stub_pi.py`](../tests/benchmark/stub_pi.py) | Python RPC stub simulating turn events, context growth, and workspace artifacts for offline smoke runs |
| [`metrics_bench.py`](../tests/benchmark/metrics_bench.py) | Windowed Parquet metrics collector (`collect_window_metrics`) reusing `llama_handler.metrics` |
| [`artifacts.py`](../tests/benchmark/artifacts.py) | Deliverable export (`benchmark/<TIMESTAMP>-{text,coding}/`, `<TIMESTAMP>-handoff-<X>-to-<Y>.md`) and fresh-context referee runner |
| [`review_pipeline.py`](../tests/benchmark/review_pipeline.py) | `preflight()`, arXiv `ARXIV_TEMPLATE_TEX` (`biblatex`/`biber`), `ARXIV_LUA_FILTER`, styled `GRAPHVIZ_DEFAULTS_DOT`, workspace `pipeline/build.py` (`diagrams`, `sync-bib`, `pdf`), `selftest()` |
| [`run_benchmark.py`](../tests/benchmark/run_benchmark.py) | CLI, workspace setup, `probe_workspace()`, turn-phase state machine, incremental `run-summary.json` |
| [`subagent_ext/`](../tests/benchmark/subagent_ext/ATTRIBUTION.md) | Vendored pi `subagent` extension (MIT, `earendil-works/pi@d28b92a1e4c1`) patched for `PI_BENCH_MAX_CONCURRENCY` / `PI_BENCH_MAX_TASKS` and post-call `PI_BENCH_REMIND_TASKS` reminders |

### Pi RPC & Isolated Agent Directory

Each test spawns one headless `pi` process:

```sh
pi --agent-dir <root>/agent-dir --session-dir <root>/sessions \
   --mode rpc --name bench-<test>-<set> --provider bench --model <id> \
   -a --no-mcp --offline
```

- **Isolated agent dir**: `setup_agent_dir()` writes `models.json` (`openai-completions`, zero cost, `supportsUsageInStreaming: true`, `maxTokens` capped to `contextWindow`), `settings.json` (`defaultTools`), `agents/*.md`, and `extensions/subagent/`.
- **Child inheritance & parallelism**: `PI_CODING_AGENT_DIR`, `PI_BENCH_MAX_CONCURRENCY`, `PI_BENCH_MAX_TASKS`, and `PI_BENCH_REMIND_TASKS=1` are passed in the process environment so spawned subagents inherit exact models/agents/concurrency limits and every completed `subagent` tool result reminds the orchestrator to update `TASKS.md` immediately (keeping `TASKS.md` single-writer and conflict-free).
- **Context growth & ceiling protection**: `set_auto_compaction(false)` is requested initially so session context grows naturally past `--min-context` (150k default). Once `--min-context` is reached (or context hits 85% of the model window), auto-compaction is re-enabled; if context hits 90% of the window or a turn ends with `stopReason=length`, the harness triggers manual RPC `compact` so the session finishes instead of stalling at the ceiling. Context size is polled via `get_session_stats` (`contextUsage.tokens`) after each turn (`max_context_tokens`, `context_target_met`). Context is never artificially padded.
- **RPC framing**: `PiRpcClient` reads JSONL stdout via buffered line iteration, records every line to `transcript.jsonl`, matches responses by `id` while preserving interleaved/early `agent_settled` and error events, and sends `abort` before shutdown if a turn fails to settle.

### Turn-Phase State Machine

Turns are steered by parsing the workspace's `TASKS.md` (ignoring fenced code blocks and indented non-task sub-steps, matching `T<phase>.<n>` checkboxes and `(BLOCKED)` markers) plus git/artifact probes:

```text
initial ─► nudge (once, only if TASKS.md has 0 parsed tasks)
        ─► continuation* (while open unblocked tasks > 0)
        ─► verify (once, when all tasks are done or blocked)
        ─► finalize (once, requests BENCHMARK_SUMMARY.md)
```

A test stops when `BENCHMARK_SUMMARY.md` exists **and** `tasks_open_unblocked == 0`, when no further phase applies, or when `--max-turns` is reached.

### Workspace & Git Layout

```text
./benchmark/
├── <YYYYMMDDTHHMMSSZ>/                # live run workspace (cleaned on approval / --clean)
│   ├── agent-dir/                     # deterministic models.json, settings.json, agents/, extensions/subagent/
│   ├── sessions/                      # pi session store
│   ├── harness.log                    # timestamped orchestrator + subagent/TASKS.md/commit milestone log
│   ├── run-summary.json               # updated incrementally after each completed test
│   └── <config-set>/
│       ├── code/
│       │   ├── repo/                  # cloned target repo (HEAD on bench/integration; bench/base untouched)
│       │   ├── wt/                    # subagent git worktrees (isolated per run/set/test)
│       │   ├── transcript.jsonl       # full RPC stdout JSONL
│       │   └── stderr.log
│       └── text/
│           ├── workspace/             # git-initialized review workspace (paper.pdf, paper.txt, pipeline/preamble.tex)
│           ├── wt/                    # subagent git worktrees
│           ├── transcript.jsonl
│           └── stderr.log
├── <TIMESTAMP>-coding/                # exported coding deliverables + REFEREE_ASSESSMENT.md
└── <TIMESTAMP>-text/                  # exported text deliverables + REFEREE_ASSESSMENT.md
```

- **Workspace setup**: Local git identity and `commit.gpgsign=false` / `tag.gpgsign=false` are configured; scaffolding is committed on `bench/base`, then `bench/integration` is checked out so `bench/base..HEAD` accurately counts agent commits.
- **Python test deps**: For `code` repos with `pyproject.toml`/`setup.py`, the harness creates `.venv` (excluded via `.git/info/exclude`) and installs `-e .` plus `pytest>=7.1.3,<9`, `pytest-cov>=4,<6`, and `coverage[toml]>=7` explicitly (needed because `rdflib 7.6.0` declares test deps in a Poetry group that `uv` ignores for extras). Non-Python repos skip `.venv` with a warning.
- **Cleanup policy**: When all tests finish successfully in an interactive terminal (unless `--keep-workspace` / `--no-clean` or `LLAMA_HANDLER_NON_INTERACTIVE=1` is set), the harness prompts to delete the working `<STAMP>/` directory while leaving exported `benchmark/<TIMESTAMP>-{text,coding}/` deliverables and `<metrics-dir>/benchmark/` files intact. Pass `--clean` to delete automatically without prompting. Incomplete or failed runs are never auto-deleted unless `--clean` is passed, and print the exact `--resume` command.
- **Resuming interrupted runs (`--resume`)**: Passing `--resume <run-dir>` or `--resume latest` (or `BENCH_RESUME`) reuses the existing run directory and `stamp`:
  - Tests already marked `ok` or `ok-with-warnings` in `run-summary.json` are skipped.
  - Existing git workspaces, worktrees, branches, `TASKS.md`, `handoff/`, and `chapters/` are preserved without re-cloning or resetting.
  - For an interrupted test, the harness locates its `pi` session under `<root>/sessions/`, strips any truncated trailing JSON line, appends synthetic interrupted `toolResult` entries for any unanswered trailing `toolCall`s (so OpenAI-compatible engines accept the resumed history cleanly), and restarts `pi` with `--session <file>` (or starts a fresh session if `--resume-fresh-session` is set).
  - If the resumed workspace is already complete (`BENCHMARK_SUMMARY.md` present and 0 open unblocked tasks), agent turns are skipped and the harness jumps straight to windowed metrics, artifact export, and referee assessment.
  - Original `start_utc` is recovered from `run-summary.json`, the `pi` session header, or `harness.log` so windowed Parquet metrics span the full test.

### Deliverable Export & Fresh-Context Referee Assessment

After each test completes (and after `end_utc` is recorded for windowed metrics so the benchmark Parquet file is never polluted by referee calls), the harness drops human-inspectable deliverables under `benchmark/` in the caller's working directory (or `--output-dir` / `BENCH_OUTPUT_DIR`):

- **Text task — `benchmark/<TIMESTAMP>-text/`**
  - Compiled `review.pdf` (excluding input `paper.pdf`)
  - Quarto/Markdown sources (`main.qmd`, `chapters/*.qmd`, `TASKS.md`, `BENCHMARK_SUMMARY.md`, `handoff/*.md`)
  - Annotated UTF-8 BibLaTeX files (`references.bib`, `bib/*.bib`)
  - Graphviz diagram sources & renders (`figures/*.dot`, `figures/*.pdf`, `figures/*.png`)
  - `REFEREE_ASSESSMENT.md`
- **Code task — `benchmark/<TIMESTAMP>-coding/`**
  - Raw documented handoffs as **`<TIMESTAMP>-handoff-<X>-to-<Y>.md`** extracted from every `subagent` tool exchange in `transcript.jsonl` (both outbound assignments such as `orchestrator-to-worker` / `orchestrator-to-reviewer` and inbound reports/verdicts such as `worker-to-orchestrator` / `reviewer-to-orchestrator`, preserving all raw comments plus good and bad assessments), plus any workspace `handoff/*.md` documents
  - `TASKS.md` and `BENCHMARK_SUMMARY.md`
  - `REFEREE_ASSESSMENT.md`

Root-level `/benchmark/` is listed in `.gitignore` so runs invoked from the repo root never pollute commits (without affecting `tests/benchmark/`).

**Fresh-context referee (`REFEREE_ASSESSMENT.md`):**
- Spawned in a **separate `pi` process** with a fresh session directory (`referee-sessions/`) and read-only tools (`read, grep, find, ls, bash`), with zero access to the main session history or orchestrator transcript.
- Given only the starting task specification, the baseline for comparison (`bench/base` vs `bench/integration` + test suite for `code`; `paper.txt`/`paper.pdf` vs `review.pdf`/`main.md`/`chapters/*.md` for `text`), and explicit instructions to act as a **hard, just, and fair referee**.
- Captures the referee's final assessment via `get_last_assistant_text` (falling back to `referee-transcript.jsonl`) and writes `REFEREE_ASSESSMENT.md` into the test's output folder. Disable with `--skip-referee` if needed.

### Windowed Metrics & Post-Checks

- After each test finishes, `collect_window_metrics()` parses the running engine container's full logs (so request overlap calculations are exact across window boundaries), slices records whose `stopped_at_utc` (or `started_at_utc` for error/in-flight rows) lies inside `[start_utc, end_utc]`, embeds the content-addressed config snapshot, and writes:
  ```text
  <metrics-dir>/benchmark/inference_metrics_benchmark-<test>-<set>_<stamp>.parquet
  ```
- Placing benchmark files under `<metrics-dir>/benchmark/` keeps them completely separate from `llama-handler metrics` incremental scans (which glob `<metrics-dir>/*.parquet` non-recursively; see [metrics.md](metrics.md)).
- Missing `pyarrow` or a missing/broken `models-config.yaml` degrades to a warning instead of aborting the run.
- **Completion & post-checks**: A test is marked `ok` / `ok-with-warnings` only when all unblocked tasks are done, `BENCHMARK_SUMMARY.md` exists, and (for `text`) `review.pdf` is a valid PDF; otherwise it is marked `incomplete` (exit code `1`, resumable via `--resume`). Setup failures, `pi` process errors, unsettled turns, or turns ending with an engine error mark a test `failed` and stop the turn loop immediately. Advisory counts (`tasks_*`, `worktrees`, `commits`, `branches`, `handoffs`, `chapters`, `pdf_ok`, `summary_ok`, `transcript_lines`, `stderr_bytes`) are recorded in `run-summary.json`.

## Live Monitoring & Operational Notes

**Track a running benchmark** (`RUN=./benchmark/<STAMP>`):
- Orchestrator & milestone progress (subagent role/task start & stop with verdicts/usage, `TASKS.md` progress diffs, key file updates, git commits): `tail -f "$RUN/harness.log"` (also printed to stdout unless `--quiet`)
- Raw RPC / tool stream: `tail -f "$RUN/p4/<test>/transcript.jsonl" | jq -c 'select(.type == "tool_execution_start" or .type == "tool_execution_end" or .type == "turn_end" or .type == "agent_settled") | {type, toolName, isError}'`
- Task & git state: `watch -n 5 cat "$RUN/p4/code/repo/TASKS.md"` (or `text/workspace/TASKS.md`), `git -C ... worktree list`, `git -C ... log --oneline bench/base..HEAD`
- Active subagent processes: `pgrep -af pi`

**Known limits:**
- **Thinking-level compatibility**: `pi` defaults to `medium`, which some engine chat templates reject (Radiance's Qwen4 template accepts `none`, `minimal`, `low`, `high`, `xhigh` and returns HTTP 400 on `medium`). The harness passes `--thinking` explicitly (default `high`, override via `--thinking` / `BENCH_THINKING`) and fails fast if a turn ends with an engine error.
- **Transcript size**: `transcript.jsonl` records every streaming RPC event (including subagent `tool_execution_update` payloads) and can grow to several hundred MB on hour-long runs.
- **150k context target**: Monitored via `get_session_stats` (`max_context_tokens`, `context_target_met`) without artificial prompt padding.
- **Timestamp-less log rows**: Engine log records lacking both `stopped_at_utc` and `started_at_utc` cannot be placed in a wall-clock window and are excluded from windowed Parquet files.
