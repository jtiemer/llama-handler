# Benchmark harness — implementation TASKS.md

> **Handoff document.** This file tracks the implementation of the pi-agent
> benchmark harness (`tests/benchmark/`). It is kept handoff-ready at all
> times: every step states what it does, its status, and any blocking detail.
>
> Note: this TASKS.md tracks *harness implementation*. The benchmark itself
> makes the model-under-test maintain its *own* TASKS.md inside each run
> workspace (see `prompts.py`); the two files are unrelated.

## What this is

An opt-in benchmark that drives **pi-agent** (earendil-works/pi, `pi` on PATH)
headlessly (RPC mode) against the locally running model engine
(`http://127.0.0.1:8080` per `~/.config/llama-handler/models-config.yaml`;
currently Radiance / `qwen4-35b-a3b-iq4r`, 200k ctx) and runs two tasks in
sequence per config set:

1. **`code`** — clone [rdflib](https://github.com/RDFLib/rdflib) pinned to the
   current release, act as senior dev: analyze, write TODOs into the repo's
   `TASKS.md`, dispatch parallel subagents (max = config parallelism) each in
   its own git worktree under `/tmp/...`, adversarial-review every change with
   a fresh-context subagent, rework on issues, merge when tests pass.
2. **`text`** — read the Stiglitz paper (PDF copied into the workspace),
   produce a critical review + re-evaluation as granular chapters (≥4, each
   its own TODO + parallel subagent in its own worktree), adversarial-review
   each chapter, consolidate into markdown, style/consistency passes
   (parallel), and build one PDF via pandoc → lualatex → KOMA-Script
   (`scrartcl`).

Turns are driven by a state machine (decision D8): `initial` → `nudge` (only
if TASKS.md missing/unparsable) → `continuation`* → `verify` → `finalize`;
each turn is steered by parsed TASKS.md state + artifact probes. A test stops
when `BENCHMARK_SUMMARY.md` exists and no tasks are open, or the turn budget
is exhausted.

Per test: record UTC start/end, then collect engine metrics from container
logs for exactly that window (same `MetricRecord` schema as
`llama-handler metrics`, via imports only — `src/` is NOT modified) and write
`inference_metrics_benchmark-<test>-<set>_<stamp>.parquet` into
`<metrics-dir>/benchmark/` (decision D4). A `run-summary.json` (plus a copy in
the metrics dir) records engine, turns, context growth vs the 150k target,
metrics counts, and advisory post-checks.

Runs are gated behind `LLAMA_HANDLER_BENCH=1` for pytest; the script itself
runs standalone: `uv run python tests/benchmark/run_benchmark.py --help`.

## Status legend

- `[x]` done and verified
- `[~]` in progress
- `[ ]` pending
- `[!]` blocked (state what is missing)

**Resume here:** none — implementation complete and verified (step 10). The
only remaining item is the first *live* run once `pi` is installed
(`LLAMA_HANDLER_BENCH=live uv run pytest tests/test_benchmark.py` or the
script directly); see Known limitations.

## Steps

### 1. Research & grounding — `[x]`

- pi-agent identified as earendil-works/pi (MIT). Not installed on this host;
  user confirmed: assume `pi` on PATH, configurable via `--pi-bin`/`PI_BIN`;
  verify harness with a stub. *(2026-12-13)*
- Headless surfaces confirmed from pi docs: `--mode rpc` (JSONL stdin/stdout,
  strict LF framing; `prompt` → wait for `agent_settled`),
  `get_session_stats` → `contextUsage.tokens` (context-growth monitor),
  `set_auto_compaction` (disabled so context can grow past 150k),
  `--agent-dir` (isolated config: models.json, agents/, extensions/),
  `-a` (project trust for AGENTS.md), AGENTS.md auto-discovery from cwd,
  `--offline`/`--no-mcp` for hygiene.
- Subagent extension: vendored from
  `packages/coding-agent/examples/extensions/subagent/` (MIT, attribution in
  `subagent_ext/ATTRIBUTION.md`). Tool `subagent` supports single/parallel
  (≤MAX_PARALLEL_TASKS, MAX_CONCURRENCY concurrent)/chain modes; children run
  `pi --mode json -p --no-session` (fresh isolated context — satisfies the
  adversarial-reviewer requirement structurally); per-task `cwd` supported
  (→ worktrees). Constants patched to read `PI_BENCH_MAX_CONCURRENCY` /
  `PI_BENCH_MAX_TASKS` env (fallback 4/8) so config sets drive parallelism.
- Extension placement: `<agent-dir>/extensions/subagent/` (directory layout,
  as the upstream example ships); per extensions.md, auto-discovery reads
  `<agent-dir>/extensions/`. `index.ts` imports only `./agents.ts` + pi
  packages — the example's `README.md`, `agents/`, `prompts/` dirs are NOT
  vendored (not imported; harness writes its own agent defs).
- Child agent-dir inheritance: children are spawned without `--agent-dir`;
  harness sets `PI_CODING_AGENT_DIR` explicitly in the RPC process env so
  children resolve the same models.json/agents. *(inference from cli.md
  "--agent-dir ... is passed on to processes Pi starts" + env inheritance;
  re-verify on first real pi run)*
- Target repo: rdflib pinned to current release **7.6.0** (user choice).
  Test deps live in a poetry group (`[tool.poetry.group.tests.dependencies]`:
  pytest, pytest-cov, coverage) — uv ignores poetry groups for extras, so the
  harness installs them explicitly (decision D11).
- Paper: `stiglitz-rethinking-macro-what-failed-and-how-to-fix-it.pdf`
  lives at `tests/benchmark/` on disk but is NOT tracked (repo .gitignore
  excludes `*.pdf`); place it manually or pass `--paper`. The text test
  copies it into the run workspace and warns if absent. `pdftotext`
  extraction verified: 202 KB text.
- Toolchain: pandoc ✓, lualatex ✓, `scrartcl.cls` ✓, pdftotext ✓,
  python3.14 ✓ (3.14.8 on host). quarto NOT installed and NOT needed
  (pandoc→lualatex→KOMA covers the requested pipeline). node/npm absent →
  stub pi is Python.
- Live engine: Radiance on :8080, model `qwen4-35b-a3b-iq4r`, n_ctx 200000,
  tools+reasoning per `/v1/models`.

### 2. Branch + scaffold — `[x]`

- [x] Branch `benchmark/pi-agent-eval` off main.
- [x] `tests/benchmark/` package skeleton + this TASKS.md.
- [x] Remaining modules (steps 3–9) — all delivered.

### 3. Vendored subagent extension — `[x]`

- [x] `index.ts` (1258 ln) + `agents.ts` (157 ln) from
      earendil-works/pi@`d28b92a1e4c1` (2026-12-13) into `subagent_ext/`,
      `ATTRIBUTION.md` (MIT, upstream paths, commit, excluded dirs noted) +
      `UPSTREAM-LICENSE`.
- [x] Patch: `MAX_PARALLEL_TASKS`/`MAX_CONCURRENCY` → `benchEnvInt()` reading
      `PI_BENCH_MAX_TASKS`/`PI_BENCH_MAX_CONCURRENCY` (fallbacks 8/4); marked
      `BENCH-PATCH`; `setup_agent_dir` re-checks the marker at copy time.
- [x] Patch minimal (2 consts + 1 helper); TS not linted by repo ruff.

### 4. Config + prompts — `[x]`

- [x] `config.py`: `ConfigSet` (name, parallelism, max_tasks),
      `CONFIG_SETS = (p4: 4/8,)` (single set per user decision; loop supports
      more), `BenchmarkOptions` + `from_env()` (PI_BIN, BENCH_BASE_URL,
      BENCH_MODEL, BENCH_WORKSPACE, BENCH_METRICS_DIR, BENCH_MIN_CONTEXT,
      BENCH_REPO_REF) + CLI wiring in `run_benchmark.py`.
- [x] `prompts.py`: AGENTS.md (code) — senior-dev rules: branch before
      coding, commit per turn, merge when done+tests pass, fix tests (never
      skip to force green), TASKS.md discipline, subagent dispatch rules
      (≤ parallelism concurrent, worktree-per-subagent under /tmp created
      *before* dispatch + passed as task `cwd`, handoff doc per subagent,
      adversarial fresh-context review, rework loop ≤3, conflict
      minimization via disjoint areas), DOs/DON'Ts.
- [x] `prompts.py`: AGENTS.md (review) — paper understanding → TASKS.md
      (critical review + ≥4 chapter TODOs) → parallel chapter subagents in
      worktrees → per-chapter adversarial review → consolidation →
      style/consistency passes (parallel + final serial flow pass) → PDF via
      the pinned pandoc command (KOMA scrartcl, seeded
      `pipeline/preamble.tex`), no fabricated citations, DOs/DON'Ts.
- [x] Turn prompts per test: initial + `nudge`/`continuation`/`verify`/
      `finalize` (state-aware; observed TASKS.md/chapter/PDF counts injected).
- [x] Handoff-doc template (`HANDOFF_TEMPLATE`): mission, workspace
      (worktree path, branch, base, owned areas, orchestrator-owned files),
      expected behavior, DOs, DON'Ts, exact report format, escalation.
- [x] Agent definitions (`AGENT_DEFS` → `<agent-dir>/agents/`): `worker`,
      `reviewer` (read-only + bash, never edits), `chapter-writer`,
      `chapter-reviewer`, `style-editor` (frontmatter name/description/tools;
      model omitted → inherits session model).

### 5. Pi RPC runner + stub — `[x]`

- [x] `pi_runner.py`: `detect_engine()` (engines.detect_live_engine
      signature → `/v1/models` model id → `/props` n_ctx → managed-container
      target mapping), `setup_agent_dir()` (models.json provider `bench`
      openai-completions w/ zero cost + supportsUsageInStreaming; settings.json
      defaultTools incl. grep/find/ls; agents/; extensions/subagent/),
      `PiRpcClient` (spawn, JSONL reader thread w/ transcript file, response
      matching by id, `prompt`→`agent_settled` barrier, auto_retry/extension
      error capture, `get_session_stats` context polling, best-effort
      `set_auto_compaction(false)`, abort, clean shutdown, stderr capture),
      `build_pi_cmd`/`pi_env`.
- [x] `stub_pi.py`: Python RPC peer (prompt ack + synthetic event sequence
      w/ growing usage, get_state/get_session_stats/set_*/abort/unknown-cmd
      handling, EOF exit) + simulated workspace side effects (TASKS.md
      checkbox progression, handoff doc, chapters, placeholder PDF, summary)
      so probes + phase machine are exercised without pi.
- [x] Env for children: `PI_CODING_AGENT_DIR`, `PI_BENCH_MAX_CONCURRENCY`,
      `PI_BENCH_MAX_TASKS` (+ `BENCH_TEST`, optional `BENCH_STUB_DEFER_SUMMARY`
      passthrough for the stub).

### 6. Windowed metrics — `[x]`

- [x] `metrics_bench.py::collect_window_metrics(target, start, end, tag, ...)`:
      mirrors `collect_metrics` plumbing for one target (container_info →
      extract_container_meta → fetch_container_logs → parse_radiance_logs |
      parse_llama_logs → compute_request_overlaps) then keeps records with
      `stopped_at_utc or started_at_utc` inside [start, end]; config snapshot
      via build_config_snapshot/save_config_snapshot; writes
      `<metrics_dir>/benchmark/inference_metrics_<tag>_<stamp>.parquet`
      (always written, even 0 rows); returns path+counts.
- [x] Self-test mode `--metrics-selftest`: **last-hour** window (bounded and
      fast; not full history) against the live container → verified
      2026-12-13: 71 request rows + config snapshot written.

### 7. Review PDF pipeline helper — `[x]`

- [x] `review_pipeline.py`: `preflight()` (pandoc, lualatex, kpsewhich +
      scrartcl.cls → actionable Arch hints), seeded KOMA `PREAMBLE_TEX`
      (heading color, header/footer rules, microtype, toc depth),
      `PANDOC_ARGS` (single source of truth — AGENTS.md embeds it),
      `build_pdf()` + `selftest()`.
- [x] Smoke caught a real bug: `--include-in-header=preamble.tex` didn't
      match the seeded `pipeline/preamble.tex` → fixed; selftest then built a
      real 9.4 KB PDF (2026-12-13).

### 8. Orchestrator — `[x]`

- [x] `run_benchmark.py` CLI (final flag set): `--test code|text` (sequence),
      `--config-set`, `--stub-pi`, `--pi-bin`, `--base-url`, `--model`,
      `--repo`/`--repo-ref`, `--test-cmd`, `--shallow`, `--paper`, `--workspace-root`,
      `--metrics-dir`, `--min-context`, `--max-turns`, `--turn-timeout`,
      `--python-version`, `--skip-venv`, `--skip-metrics`, `--metrics-selftest`,
      `--pdf-selftest`, `--clean`, `--quiet`. (Superseded draft flags:
      `--only` → `--test`; `--keep` → `--clean` inverted, keep is default.)
- [x] Per config set, per test (sequence): setup workspace (code: shallow-
      capable clone + `bench/base`/`bench/integration` + fixtures + venv w/
      explicit rdflib test deps; text: git init + paper copy + pdftotext +
      fixtures + pipeline) → record start_utc → drive turns via RPC (state
      machine D8; context monitor vs `--min-context`, best-effort) → record
      end_utc → collect window metrics → advisory post-checks (TASKS.md
      counts, worktrees via `git worktree list`, branches/commits, handoff
      docs, chapters, PDF, summary, transcript lines) → run-summary.json.
- [x] Workspace layout `/tmp/lh-bench/<stamp>/`: `agent-dir/`, `sessions/`,
      `harness.log`, `<test>/{repo|workspace,transcript.jsonl,stderr.log}` —
      transcripts/logs never inside the repo workspace.
- [x] Cleanup policy (D6): workspaces kept by default; `--clean` removes the
      run root *after* run-summary is copied to `<metrics-dir>/benchmark/`.

### 9. pytest entry — `[x]`

- [x] `tests/test_benchmark.py`: skipped unless `LLAMA_HANDLER_BENCH` set.
      `test_benchmark_harness_smoke` (stub pi, shallow clone, 5 turns w/
      `BENCH_STUB_DEFER_SUMMARY=1` so all phases run, tmp workspace/metrics,
      `--clean`) and `test_benchmark_live` (additionally gated on
      `LLAMA_HANDLER_BENCH=live` + `pi` on PATH/`PI_BIN`, clear skip reason).

### 10. Smoke verification — `[x]` (all 2026-12-13)

- [x] `ruff check` + `ruff format` clean on all new code (repo conventions;
      pre-commit hooks ruff/ruff-format/no-local-home-paths/ty-check(src-only)
      all compatible).
- [x] Stub end-to-end: both tests, all five turn phases exercised
      (initial→continuation×2→verify→finalize→complete), TASKS.md parsed
      (3/3 + 2/2 done), post-checks sane, run-summary.json + metrics-dir copy
      written.
- [x] `--metrics-selftest` vs live radiance: 71 request rows, config snapshot
      saved (`configs/2f00cb8353bf.yaml`).
- [x] PDF pipeline self-test: real PDF via pandoc+lualatex+scrartcl (9.4 KB)
      after the preamble-path fix.
- [x] rdflib 7.6.0 clone+pin (shallow) ✓; venv on 3.14 with explicit test
      deps ✓ (pytest 8.4.2 in `.venv`, editable rdflib installed; found +
      fixed the missing-`dev`-extra issue → D11).
- [x] pytest: 2 skipped by default; `LLAMA_HANDLER_BENCH=1` → smoke PASSED,
      live SKIPPED; full suite otherwise green (60 passed, 2 skipped).

### 11. Handoff polish — `[x]`

- [x] TASKS.md statuses final; decisions log complete (D1–D11); limitations
      listed below.
- [x] Commit on branch `benchmark/pi-agent-eval` (no `src/` changes; paper
      PDF moved to `tests/benchmark/` on disk, stays untracked).

## Decisions log

- **D1 — pi assumed on PATH** (user): binary configurable via `--pi-bin` /
  `PI_BIN`, default `pi`; stub mode (`--stub-pi`) for verification without
  pi installed. Real-run verification deferred until user installs pi.
- **D2 — RPC mode, one process per test run**: multi-turn via repeated
  `prompt` + `agent_settled` barriers; `get_session_stats` for context
  monitoring; auto-compaction disabled (`set_auto_compaction false`) so
  context can grow ≥150k toward the 200k window. Harness logs achieved max
  context; the 150k target is *tuned-for and monitored*, not artificially
  padded (padding would degrade benchmark quality).
- **D3 — rdflib pinned to release 7.6.0** (latest at pin time; `--repo-ref`
  overrides). Full clone by default (real history → realistic merges);
  `--shallow N` for smoke.
- **D4 — benchmark parquet in `<metrics-dir>/benchmark/`**: default
  `scan_existing_watermarks` globs `<metrics-dir>/*.parquet` (non-recursive),
  so benchmark files never enter the default incremental stream (no
  watermark contamination, no silent skipping); benchmark and default
  collections stay independent. Filenames carry `_benchmark-<test>-<set>_`.
- **D5 — parallelism plumbing**: config set parallelism=4 →
  `PI_BENCH_MAX_CONCURRENCY=4`, `PI_BENCH_MAX_TASKS=8` for the extension,
  and stated in prompts. Server-side Radiance `max-num-seqs` is already 4
  (benchmark never mutates user config).
- **D6 — workspaces under `/tmp/lh-bench/<stamp>/`**, kept by default after a
  run (benchmarks need post-mortem inspection); `--clean` removes them;
  run-summary + metrics always survive cleanup.
- **D7 — harness never commits the paper or run artifacts into the repo**;
  the paper PDF was moved to `tests/benchmark/` on disk (2026-12-13) but
  stays untracked; it is copied per run; all generated state lives in /tmp
  + metrics dir.
- **D8 — turn-phase state machine**: `initial` → `nudge` (TASKS.md
  missing/unparsable, once) → `continuation`* (open unblocked tasks) →
  `verify` (suite green, criteria hold, nothing stranded) → `finalize`
  (BENCHMARK_SUMMARY.md). Steering data: parsed TASKS.md checkboxes + git
  facts + artifact probes (`probe_workspace`). Stop: summary exists ∧ no open
  tasks, or `--max-turns`.
- **D9 — post-checks are advisory**: recorded in run-summary, never fatal;
  only setup failure, pi death, or unsettled turns mark a test `failed`.
- **D10 — stub deferred summary**: `BENCH_STUB_DEFER_SUMMARY=1` makes the stub
  withhold BENCHMARK_SUMMARY.md until prompt 5, so smoke runs exercise the
  verify/finalize phases instead of stopping at completion.
- **D11 — explicit rdflib test deps**: rdflib 7.6.0 declares pytest/pytest-cov/
  coverage in a *poetry* group; uv ignores poetry groups for extras
  (verified: `-e ".[dev]"` exits 0 but installs nothing extra → no pytest).
  Harness installs `-e . pytest>=7.1.3,<9 pytest-cov>=4,<6 coverage[toml]>=7`
  directly (matches rdflib's declared constraints).
- **D12 — repo-/paper-agnostic tests**: the code test takes any git repo via
  `--repo`/`--repo-ref` (repo name in prompts derived from the URL); the suite
  command is `--test-cmd` (default `.venv/bin/python -m pytest`, env
  `BENCH_TEST_CMD`); the venv + Python test-stack install is gated on
  `pyproject.toml`/`setup.py` (skipped with a warning for non-Python repos).
  The text test takes any PDF via `--paper`; prompts reference
  `paper.txt`/`paper.pdf` generically (no paper-specific content).

## Known limitations / open items

- pi not installed on this host → first *live* end-to-end run pending. On the
  first real run, confirm: (a) the vendored extension auto-loads from
  `<agent-dir>/extensions/subagent/` (directory layout per upstream example;
  not verified against real pi), (b) children inherit the agent dir via
  `PI_CODING_AGENT_DIR`, (c) Radiance tool-calling quality under pi's
  openai-completions client (server advertises tools support).
- `reasoning: true` in models.json with no explicit thinking-format mapping:
  pi auto-detects the reasoning format from the provider URL; if the local
  engine rejects/mishandles it, adjust `setup_agent_dir` (single place).
- 150k context target depends on model behavior (task size, subagent report
  volume); harness monitors and reports (`max_context_tokens`,
  `context_target_met`); continuation turns push toward it, never pad.
- Metrics self-test window is the last hour (bounded); per-test windows are
  exact `[start_utc, end_utc]` wall-clock. Records with neither timestamp are
  excluded from windows (cannot be placed).
