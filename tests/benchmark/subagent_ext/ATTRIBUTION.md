# Subagent extension — vendored copy

Source: [earendil-works/pi](https://github.com/earendil-works/pi),
`packages/coding-agent/examples/extensions/subagent/` at upstream commit
`d28b92a1e4c1` (2026-12-13), MIT License (see `UPSTREAM-LICENSE`,
Copyright (c) 2026 Earendil Inc.).

Local modifications (kept minimal and marked with `BENCH-PATCH` comments):

- `MAX_PARALLEL_TASKS` / `MAX_CONCURRENCY` read from the
  `PI_BENCH_MAX_TASKS` / `PI_BENCH_MAX_CONCURRENCY` environment variables
  (fallbacks: upstream defaults 8 / 4), so the benchmark harness can drive
  subagent parallelism from its config sets.
- When `PI_BENCH_REMIND_TASKS=1` is set, appends a one-line reminder to
  completed `subagent` tool responses prompting the orchestrator to update
  `TASKS.md` immediately before the next dispatch or merge (preserving
  single-writer integrity on `TASKS.md`).

Not vendored: the example's `README.md`, `agents/` (sample agent definitions)
and `prompts/` directories. `index.ts` does not import them; the harness
writes its own agent definitions into `<agent-dir>/agents/` at setup time
(see `tests/benchmark/prompts.py`).

Everything else is verbatim upstream. To refresh: re-download
`index.ts` + `agents.ts` from the paths above, re-apply the patch, and bump
the commit reference here.
