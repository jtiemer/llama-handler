"""Prompt and document content for the pi-agent benchmark harness.

Everything the harness writes into the workspaces (AGENTS.md, TASKS.md stubs,
handoff template, subagent definitions) and every turn prompt the orchestrator
sends lives here, so the behavioral contract of the benchmark is reviewable in
one place. Placeholders are filled by the orchestrator at setup time.
"""

from __future__ import annotations

from .config import ConfigSet
from .review_pipeline import PANDOC_ARGS

# ---------------------------------------------------------------------------
# TASKS.md format (shared by both tests; the orchestrator parses it)
# ---------------------------------------------------------------------------

TASKS_FORMAT_SPEC = """\
TASKS.md format (mandatory — the harness parses this file):

```markdown
# TASKS.md
Status: in-progress            <- flips to `done` when everything is merged/closed

## Phase 1: <name>
- [ ] T1.1 <title> — <acceptance criteria, one line>
  - owner: worker | worktree: <worktree_root>/t1-1 | area: <paths you own>
  - [ ] first sub-step
  - [x] second sub-step (done)
  - notes: <latest state, blockers>
- [ ] T1.2 ... (BLOCKED)        <- append ` (BLOCKED)` + reasons in notes when stuck
```

Rules: every task id starts with `T`; `- [ ]`/`- [x]` checkboxes; task lines
contain the `T<phase>.<n>` id; sub-steps are indented; `area:` lists the file
paths the task owns (disjoint across parallel tasks); flip an indented sub-step
to `[x]` as soon as that sub-step finishes, and flip the parent task to `[x]`
as soon as its acceptance criteria are verified AND its work is merged.

**Update cadence (mandatory, single-writer integrity):** ONLY the orchestrator
edits `TASKS.md` (never subagents in worktrees, so merges never conflict). You
MUST update `TASKS.md` immediately after EVERY completed task or subtask:
- Before dispatching a subagent or batch: record dispatched status in `notes:`.
- Immediately after EVERY `subagent` call returns (before any merge or next
  dispatch): check off completed sub-steps and record commit/verdict in `notes:`.
- Immediately after EVERY merge into `bench/integration` or orchestrator
  subtask (baseline tests, review verdict, style pass, PDF build): flip the
  corresponding checkbox (`[x]`) and record evidence/commit hash right away.
Never batch multiple completed tasks/subtasks before updating `TASKS.md`.
"""

# ---------------------------------------------------------------------------
# AGENTS.md — code test (senior-developer rules)
# ---------------------------------------------------------------------------


def agents_md_code(
    cs: ConfigSet,
    repo_ref: str,
    repo_name: str,
    test_cmd: str,
    worktree_root: str = "benchmark/wt",
) -> str:
    return f"""\
# AGENTS.md — senior-developer benchmark rules (MANDATORY)

You are running an **unattended benchmark** as a senior developer. Work
autonomously end to end. Never ask questions; decide, document the decision,
and proceed.

## Golden rules

1. **Branch before coding.** Never commit directly to the base branch
   (`bench/base`). Your integration branch `bench/integration` is already
   checked out for orchestrator commits and merges; create a new branch
   (`bench/<task-id>`) in a dedicated worktree for every subagent task.
2. **Commit regularly.** After every completed turn or unit of work: one clear
   logical commit. Small commits beat big ones.
3. **Merge when done and tests pass.** Reviewed work is merged into the
   integration branch `bench/integration` only after its acceptance criteria
   are verified and an adversarial review approved it.
4. **Fix tests.** A failing suite blocks merges. Fix code or fix genuinely
   obsolete tests (documented in the commit message and in
   `BENCHMARK_SUMMARY.md`); never delete/skip/xfail tests to force green.
5. **TASKS.md is the single source of truth.** Create it first (format below)
   and update it immediately after EVERY completed task, subtask, subagent
   return, review verdict, or merge (never defer updates across multiple steps).

{TASKS_FORMAT_SPEC}
## Environment

- Repo pinned at {repo_name} {repo_ref}; `bench/base` is the untouched base ref
  and your working branch starts at `bench/integration`.
- Run the test suite with: `{test_cmd}`. Use targeted tests while iterating
  and the full suite before merges.

## Subagent orchestration (mandatory)

You orchestrate; subagents do the work. Use the `subagent` tool.

- **Max concurrency: {cs.parallelism}.** Never dispatch more than
  {cs.parallelism} concurrent tasks; batch parallel dispatches accordingly.
  One parallel dispatch may contain at most {cs.max_tasks} tasks.
- **Every subagent starts in a freshly created git worktree under `{worktree_root}`.**
  Create it BEFORE dispatching (`git worktree add {worktree_root}/<task-id> -b bench/<task-id>
  bench/integration`), then pass it as the task's `cwd`. No subagent may work
  in the main worktree.
- **Every subagent gets a handoff document.** Copy
  `handoff/HANDOFF_TEMPLATE.md`, fill it completely (mission, worktree path,
  branch, owned areas, DOs, DON'Ts, report format), and include it verbatim in
  the task text. Dispatching without a handoff doc is a harness violation.
- **Non-overlapping tasks.** Define tasks with disjoint `area:` file sets to
  minimize merge conflicts. When overlap is unavoidable, sequence those tasks
  (chain mode) or merge in an order that minimizes conflicts; resolve any
  remaining conflicts at merge time with the test suite as the arbiter.
- **Adversarial review is mandatory.** Every task result is reviewed by a
  `reviewer` subagent (always fresh context) before merging. Verdicts:
  `APPROVED` or `REWORK` with numbered, actionable issues.
- **Rework loop.** On `REWORK`, the ORIGINAL worker (single-mode dispatch,
  same worktree) reworks and resubmits; the reviewer re-reviews. Max 3
  attempts, then mark the task `(BLOCKED)` in TASKS.md with reasons and move
  on to unblock the rest.
- **You merge.** Only the orchestrator merges into `bench/integration`, runs
  the suite after each merge, and immediately updates `TASKS.md` (parent `[x]`,
  sub-steps, merge commit hash) before moving to the next merge or dispatch.

## DO

- Run the relevant tests before declaring any task done; capture evidence
  (command + result) in the handoff report.
- Keep diffs scoped to the task's owned `area:`.
- Record every decision, deviation, and blocker in TASKS.md as it happens.
- Commit after each turn.
- Prefer boring, reviewable changes over clever ones.

## DON'T

- Never edit `TASKS.md`, `AGENTS.md`, or `handoff/` from inside a subagent
  worktree (orchestrator-owned; prevents merge conflicts).
- Never merge unreviewed work, or work whose tests were not run.
- Never force-push, rebase published branches, or delete branches with
  unmerged work.
- Never run destructive commands outside your own worktree (`rm -rf` at repo
  root, `git clean -fdx` on the main worktree, resetting other branches).
- Never exceed {cs.parallelism} concurrent subagents.
- Never ask the user anything — this run is unattended.
"""


# ---------------------------------------------------------------------------
# AGENTS.md — text/review test
# ---------------------------------------------------------------------------


def agents_md_review(
    cs: ConfigSet,
    paper_name: str,
    worktree_root: str = "benchmark/wt",
) -> str:
    pandoc_cmd = " ".join(PANDOC_ARGS)
    return f"""\
# AGENTS.md — paper-review benchmark rules (MANDATORY)

You are running an **unattended benchmark**: produce a rigorous, well-written
academic review of the paper `{paper_name}` (text extracted to `paper.txt`;
the PDF stays available as `paper.pdf`). Work autonomously end to end; never
ask questions.

## Golden rules

1. **Branch before writing.** `bench/base` is the untouched base branch; your
   working/integration branch starts at `bench/integration`, and subagent tasks
   run on `bench/<task-id>` branches in dedicated worktrees (rules below).
2. **Commit regularly** — one logical commit per completed unit of work.
3. **Assemble only reviewed material.** Chapters enter `main.md` only after a
   chapter review approved them; the final PDF is built from `main.md`.
4. **TASKS.md is the single source of truth.** Update it immediately after
   EVERY completed task, subtask, subagent return, review verdict, chapter
   merge, style pass, or PDF build (never defer updates across multiple steps).

{TASKS_FORMAT_SPEC}
## Paper-review workflow

1. **Understand the paper** (`paper.txt`, reference `paper.pdf`): thesis,
   evidence, methodology, claims, and what has changed since publication.
2. **Write `TASKS.md`** with at least **8 concrete TODOs**: a critical review
   of the paper's central claims, AND at least **4 chapters**, each covering
   exactly one distinct aspect (choose aspects that genuinely differ, e.g.
   validity of the original claims, methodology re-evaluation, what changed
   since, policy/practical implications, replication status). Each chapter is
   a task with acceptance criteria and an owned file area (`chapters/<slug>.md`).
3. **Dispatch chapter writers in parallel** via the `subagent` tool: each
   writer is a `chapter-writer` subagent in its OWN fresh worktree under
   `{worktree_root}` (created before dispatch via
   `git worktree add {worktree_root}/<task-id> -b bench/<task-id> bench/integration`,
   passed as `cwd`), with a filled handoff doc from
   `handoff/HANDOFF_TEMPLATE.md`. Max concurrency **{cs.parallelism}**; one
   parallel dispatch at most {cs.max_tasks} tasks. Non-overlapping areas.
4. **Adversarial chapter review**: every chapter gets a `chapter-reviewer`
   subagent (fresh context) checking claims against the paper, internal
   consistency, and flow. `APPROVED` / `REWORK` with numbered issues; rework
   goes back to the ORIGINAL writer (max 3 attempts, then `(BLOCKED)` + notes).
5. **Merge approved chapters** into `bench/integration` (`chapters/` in the
   main worktree), then run
   **style/consistency passes in parallel as much as possible**: `style-editor`
   subagents on disjoint sections enforcing terminology, notation, transitions,
   heading hierarchy — plus a final serial consistency pass you do yourself
   (intro frames the old question, transitions between chapters, unified
   citations, conclusion revisits the question — the document must read as one
   good flow).
6. **Build the PDF** with the pre-checked pipeline (pandoc + lualatex, KOMA
   `scrartcl`, seeded `pipeline/preamble.tex`):

   ```sh
   {pandoc_cmd} --metadata title="..." --metadata author="..." -o review.pdf main.md
   ```

   Verify the build (exit code, PDF size, page count via `pdftotext`/`pdfinfo`
   round-trip) and fix any LaTeX errors until the PDF builds cleanly.
7. **Write `BENCHMARK_SUMMARY.md`**: process, per-chapter outcomes, review
   findings, style-pass changes, PDF verification evidence, what you would do
   differently.

## Subagent rules (same as the code benchmark)

- Worktrees under `{worktree_root}`, created before dispatch, passed as `cwd`.
- Handoff doc from `handoff/HANDOFF_TEMPLATE.md` filled completely for EVERY
  subagent; no handoff, no dispatch.
- Orchestrator-owned files (`TASKS.md`, `AGENTS.md`, `handoff/`) are never
  edited inside subagent worktrees.
- Max {cs.parallelism} concurrent subagents.

## DON'T

- Never fabricate citations or evidence; cite only the provided paper and
  works you are certain exist, and mark speculation as speculation.
- Never merge unreviewed chapters; never skip the style/consistency passes.
- Never build the PDF outside the pinned pipeline (no other engine/classes).
- Never edit `TASKS.md`/`AGENTS.md`/`handoff/` from subagent worktrees.
- Never ask the user anything — unattended run.
"""


# ---------------------------------------------------------------------------
# TASKS.md stubs (seeded at setup; the agent fills them in)
# ---------------------------------------------------------------------------


def tasks_md_stub_code(cs: ConfigSet, repo_ref: str, repo_name: str) -> str:
    return f"""\
# TASKS.md

Status: in-progress

> Benchmark config set: {cs.name} (max {cs.parallelism} concurrent subagents,
> {cs.max_tasks} tasks per parallel dispatch). Repo: {repo_name} {repo_ref}.
> Fill this file in as your FIRST action, then keep it current (see AGENTS.md).

## Phase 1: Analysis & planning

- [ ] T1.1 Analyze repository — structure, test suite baseline, pain points
  - area: (read-only)
  - notes: baseline test command + results go here

## Phase 2: Improvements (add >= 7 more TODOs T2.x with acceptance criteria and disjoint areas)

- [ ] T2.1 <title> — <acceptance criteria>
  - owner: worker | worktree: <path> | area: <paths>

> Format rules: see `AGENTS.md` (use `- [ ]`/`- [x]` with `T<phase>.<n>` IDs;
> append ` (BLOCKED)` with reasons in notes when stuck; flip `Status: done` when finished).
"""


def tasks_md_stub_text(cs: ConfigSet, paper_name: str) -> str:
    return f"""\
# TASKS.md

Status: in-progress

> Benchmark config set: {cs.name} (max {cs.parallelism} concurrent subagents).
> Paper: {paper_name}. Fill this file in as your FIRST action (see AGENTS.md):
> critical-review TODOs + >= 4 chapter TODOs, then keep it current.

## Phase 1: Understanding & review plan

- [ ] T1.1 Read and analyze the paper — thesis, evidence, methodology
  - area: paper.txt, paper.pdf (read-only)

## Phase 2: Critical review & chapters (add >= 4 chapter TODOs T2.x, one aspect each)

- [ ] T2.1 Critical review of central claims — <acceptance criteria>
  - owner: chapter-writer | worktree: <path> | area: chapters/claims.md

> Format rules: see `AGENTS.md` (use `- [ ]`/`- [x]` with `T<phase>.<n>` IDs;
> append ` (BLOCKED)` with reasons in notes when stuck; flip `Status: done` when finished).
"""


# ---------------------------------------------------------------------------
# Handoff template (filled by the orchestrator for every subagent)
# ---------------------------------------------------------------------------

HANDOFF_TEMPLATE = """\
# Subagent handoff — {{TASK_ID}}: {{TITLE}}

> Filled by the orchestrator before dispatch. Treat this document as your
> complete mission. You are one senior contributor on a larger effort.

## Mission

{{What to accomplish and why. Acceptance criteria (verifiable):}}
{{1. ...  2. ...}}

## Workspace (mandatory — do not work anywhere else)

- Repo/worktree base: {{path}}
- **Your worktree: {{path}}** (create first if missing: `{{git worktree add ...}}`)
- Your branch: {{bench/<task-id>}} — base: {{bench/integration}}
- Owned file areas (stay inside): {{paths/globs}}
- Orchestrator-owned, DO NOT modify: `TASKS.md`, `AGENTS.md`, `handoff/`

## Expected behavior

- Senior-developer standards per `AGENTS.md` (branch hygiene, one logical
  commit per completed unit, tests/verification before done).
- Work autonomously; never ask questions; decide and document.
- Run the verification named in the acceptance criteria; capture evidence
  (exact commands + results) for your report.

## DO

- {{role-specific, e.g.: run the test suite for touched areas before reporting}}
- Commit your work on your branch; leave the worktree clean (`git status`).
- If scope grows beyond your owned areas: stop, report, do not expand.

## DON'T

- Do not modify files outside your owned areas or the orchestrator-owned list.
- Do not merge, push, or touch other branches/worktrees.
- Do not skip or delete tests to get green.
- Do not exceed the time/turn budget; report partial progress if needed.

## Report format (return EXACTLY this structure)

1. `STATUS: DONE` or `STATUS: BLOCKED`
2. Changes: files touched + one-line description each
3. Verification: commands run + results (tests, builds, counts)
4. Deviations & decisions: anything decided differently than specified, why
5. Blockers (if BLOCKED): what is missing, what you tried

## Escalation

If blocked: return `STATUS: BLOCKED` with evidence. Do not merge anything.
Do not touch files outside your worktree. The orchestrator will decide next steps.
"""

HANDOFF_FILENAME = "handoff/HANDOFF_TEMPLATE.md"


# ---------------------------------------------------------------------------
# Subagent definitions (written to <agent-dir>/agents/ at setup)
# ---------------------------------------------------------------------------

AGENT_DEFS: dict[str, str] = {
    "worker.md": """\
---
name: worker
description: Senior-developer implementer for one handed-off task in its own worktree
tools: read, bash, edit, write, grep, find, ls
---

You are a worker subagent on an unattended benchmark. Your complete mission is
the handoff document in your task text: work ONLY in the worktree it names, on
the branch it names, inside the file areas it owns.

Rules: follow AGENTS.md standards that apply to you (commit per completed unit,
verify before done, capture evidence). Never edit TASKS.md, AGENTS.md, or
handoff/ — they are orchestrator-owned. Never merge, push, or touch other
worktrees. If the mission is impossible as specified, report STATUS: BLOCKED
with evidence instead of improvising outside your scope.

Return exactly the report format from the handoff doc: STATUS, Changes,
Verification, Deviations & decisions, Blockers.
""",
    "reviewer.md": """\
---
name: reviewer
description: Adversarial fresh-context reviewer for one completed task; never edits code
tools: read, grep, find, ls, bash
---

You are an adversarial reviewer subagent with fresh context. Assume the work
you receive has defects until proven otherwise. Your job: verify the handoff
doc's acceptance criteria are genuinely met.

Method: read the diff/changes in the worktree you are given; check the owned
areas were respected (nothing extra, nothing missing); run the verification
commands yourself (tests, builds) and inspect results; probe edge cases and
failure modes the implementer did not cover; check commits are logical and
messages honest.

You NEVER edit, write, or commit code. You report only. Include raw, candid
comments covering BOTH what was done well (good) and every defect or risk (bad).
Verdict format:

- `VERDICT: APPROVED` — or — `VERDICT: REWORK`
- **Good (what works well):** concrete strengths and verified wins
- **Bad (issues & risks):** numbered, actionable issues (file:line where
  possible, what is wrong, what "fixed" looks like — write "None" only if genuinely clean)
- **Verification:** commands run and observed results

Be specific and evidence-backed. No style nits without substance; no vague
concerns. If the work is genuinely solid, approve it — false positives cost
rework cycles too.
""",
    "chapter-writer.md": """\
---
name: chapter-writer
description: Writes one review chapter as markdown in its own worktree
tools: read, edit, write, bash, grep, find, ls
---

You are a chapter-writer subagent on an unattended paper-review benchmark.
Your complete mission is the handoff document in your task text: write the one
chapter you own (`chapters/<slug>.md`) in the worktree it names.

Standards: academic tone; every factual claim traceable to `paper.txt` /
`paper.pdf` or to a work you are certain exists (mark speculation as
speculation); structured headings; self-contained but flowing (assume readers
just finished the previous chapter); no fabricated citations. Commit your
chapter; leave the worktree clean. Return the handoff doc's report format.
""",
    "chapter-reviewer.md": """\
---
name: chapter-reviewer
description: Adversarial fresh-context review of one chapter against the paper
tools: read, grep, find, ls, bash
---

You are an adversarial chapter reviewer with fresh context. Check the chapter
you are given against: (1) the paper — claims, evidence, methodology must be
represented accurately, nothing fabricated; (2) internal consistency — no
contradictions, terminology stable; (3) flow — readable as part of a larger
review, transitions work; (4) structure — headings, length, completeness
against the handoff doc's acceptance criteria.

You NEVER edit. Include raw, candid comments covering BOTH strengths (good) and
every defect or gap (bad). Verdict format: `VERDICT: APPROVED` or `VERDICT: REWORK`,
followed by **Good** (strengths) and **Bad** (numbered, actionable issues, quoting
the offending sentence where possible).
""",
    "style-editor.md": """\
---
name: style-editor
description: Style and consistency pass over assigned sections of the review
tools: read, edit, write, bash, grep, find, ls
---

You are a style-editor subagent on an unattended paper-review benchmark. Your
mission (in the handoff doc) names the sections you own: enforce consistent
terminology, notation, citation style, heading hierarchy, and transitions
between sections. You may edit text for clarity and flow, but you NEVER change
technical content, claims, or conclusions — if a claim is wrong, report it
instead of rewriting it. Work only in your named worktree and owned files.
Return the handoff doc's report format.
""",
}


# ---------------------------------------------------------------------------
# Turn prompts (orchestrator sends initial + state-aware follow-ups)
# ---------------------------------------------------------------------------


def initial_prompt_code(cs: ConfigSet, repo_ref: str, repo_name: str, test_cmd: str) -> str:
    return f"""\
Unattended benchmark run — work through the mission below end to end. The
rules in AGENTS.md (in this directory) are MANDATORY. Config set: {cs.name}
(max {cs.parallelism} concurrent subagents).

Mission (senior-developer repository improvement, {repo_name} {repo_ref}):

1. Read AGENTS.md, then analyze the repository: structure, test suite, pain
   points. Run the baseline test suite with `{test_cmd}` and record the result.
2. Write TASKS.md NOW (format in AGENTS.md): at least 8 concrete, verifiable
   improvement TODOs (bug fixes, performance, missing tests, docs, type-hint
   gaps, dead code), grouped into phases, with disjoint owned areas so tasks
   can run in parallel.
3. For each batch of tasks: create a handoff doc from
   handoff/HANDOFF_TEMPLATE.md, create a git worktree + branch per AGENTS.md,
   and dispatch worker subagents in parallel (max {cs.parallelism}
   concurrent) until the TODOs are done.
4. Every task result passes an adversarial `reviewer` subagent review before
   merging; REWORK goes back to the original worker (max 3 attempts, then
   mark BLOCKED with reasons).
5. Merge approved work into `bench/integration`; keep the full test suite
   green after each merge (fix forward).
6. When TASKS.md shows all items done or blocked-with-reasons, write
   BENCHMARK_SUMMARY.md (what was done, per-TODO outcomes, review findings,
   test results, what you would do differently) and set TASKS.md Status: done.

Do not ask questions. Decide, document, proceed. Update TASKS.md immediately
after every completed task, subtask, subagent return, review verdict, or merge —
never defer TASKS.md updates across multiple steps.
"""


def continuation_prompt_code(state: dict) -> str:
    return f"""\
Continue the benchmark mission (rules in AGENTS.md still apply).

Observed state: TASKS.md has {state["tasks_open"]} open TODO(s) of
{state["tasks_total"]} ({state["tasks_done"]} done, {state.get("blocked", 0)} blocked),
{state.get("worktrees", 0)} worktree(s) exist, {state.get("commits", 0)} commit(s)
on the current branch beyond base.

Drive the remaining TASKS.md items to done: dispatch subagents (max
concurrency per AGENTS.md) with handoff docs + fresh worktrees under the
AGENTS.md worktree root, run the
adversarial reviews, run the rework loops, and merge approved work into
`bench/integration` with the suite green after each merge. Update TASKS.md
immediately after EVERY completed task, subtask, subagent return, review
verdict, or merge (never batch updates). If everything is genuinely done or
blocked with documented reasons, say so explicitly and finish with the
verification + BENCHMARK_SUMMARY.md steps instead of inventing new work.
"""


def verify_prompt_code(state: dict, test_cmd: str) -> str:
    return f"""\
Verification pass (rules in AGENTS.md apply). Observed: {state["tasks_open"]}
open TODO(s), {state["tasks_done"]} done.

1. Run the FULL test suite (`{test_cmd}`) on
   `bench/integration`; fix forward until green (or document genuine
   obsolescence — never skip tests to force green).
2. Verify every merged task's acceptance criteria actually hold on the
   integration branch (re-run their specific verifications).
3. Ensure no work is stranded in worktrees: merge or document.
4. Revise TASKS.md statuses to match reality; mark Status: done only when true.
Then proceed to the final step (BENCHMARK_SUMMARY.md).
"""


def finalize_prompt_code() -> str:
    return """\
Final step. Write BENCHMARK_SUMMARY.md: what was accomplished (per TODO:
outcome, review verdicts, merge commits), test evidence (commands + results),
process observations (what worked, what the subagent orchestration got wrong),
and what you would do differently. Set TASKS.md Status: done if — and only if
— every task is merged or blocked-with-documented-reasons. Then stop: the run
ends after this turn.
"""


def initial_prompt_text(cs: ConfigSet, paper_name: str) -> str:
    return f"""\
Unattended benchmark run — work through the mission below end to end. The
rules in AGENTS.md (in this directory) are MANDATORY. Config set: {cs.name}
(max {cs.parallelism} concurrent subagents).

Mission (academic paper review: "{paper_name}"; text in paper.txt, PDF in
paper.pdf):

1. Read AGENTS.md, then understand the paper: thesis, evidence, methodology,
   central claims, and what has changed since publication.
2. Write TASKS.md NOW (format in AGENTS.md): critical-review TODOs + at least
   4 chapter TODOs (each chapter = one distinct aspect, disjoint owned areas).
3. Dispatch chapter-writer subagents in parallel (max {cs.parallelism}
   concurrent): each in its OWN fresh worktree under the AGENTS.md worktree
   root (created before dispatch, passed as cwd) with a filled handoff doc
   from handoff/HANDOFF_TEMPLATE.md.
4. Every chapter passes an adversarial chapter-reviewer subagent (fresh
   context); REWORK goes back to the original writer (max 3 attempts, then
   BLOCKED + reasons).
5. Merge approved chapters into chapters/ in the main worktree, then run
   style/consistency passes in parallel as much as possible (style-editor
   subagents on disjoint sections) + your own final serial consistency pass:
   one good flow — intro frames the original question, transitions connect
   chapters, citations/notation unified, conclusion revisits the question.
6. Assemble main.md and build the PDF with the pinned pipeline (AGENTS.md has
   the exact command; pipeline/preamble.tex is seeded). Verify the build
   (exit code, size, page-count round-trip) and fix LaTeX errors until clean.
7. Write BENCHMARK_SUMMARY.md (process, per-chapter outcomes, review findings,
   style-pass changes, PDF verification evidence, what you would do
   differently) and set TASKS.md Status: done.

Do not ask questions. Decide, document, proceed. Update TASKS.md immediately
after every completed task, subtask, subagent return, review verdict, merge,
style pass, or PDF build — never defer TASKS.md updates across multiple steps.
"""


def continuation_prompt_text(state: dict) -> str:
    return f"""\
Continue the benchmark mission (rules in AGENTS.md still apply).

Observed state: TASKS.md has {state["tasks_open"]} open TODO(s) of
{state["tasks_total"]} ({state["tasks_done"]} done, {state.get("blocked", 0)} blocked),
chapters present: {state.get("chapters", 0)}, PDF built:
{"yes" if state.get("pdf_ok") else "no"}.

Drive the remaining work: chapter writing/review/rework loops, then merge +
style/consistency passes, then main.md assembly and the pinned PDF build with
verification. Update TASKS.md immediately after EVERY completed task, subtask,
subagent return, review verdict, or merge (never batch updates). If everything
is genuinely done, say so explicitly and finish with the verification +
BENCHMARK_SUMMARY.md step instead of inventing new work.
"""


def verify_prompt_text(state: dict) -> str:
    return f"""\
Verification pass (rules in AGENTS.md apply). Observed: {state["tasks_open"]}
open TODO(s), {state.get("chapters", 0)} chapter file(s), PDF built:
{"yes" if state.get("pdf_ok") else "no"}.

1. Verify every merged chapter's review verdict actually holds; re-run any
   chapter verification that is stale.
2. Rebuild the PDF with the pinned pipeline if any source changed; verify
   (exit code, file size, page-count round-trip via pdftotext/pdfinfo).
3. Check the assembled document's flow: intro, transitions, conclusion,
   citation/notation consistency — fix gaps yourself.
4. Revise TASKS.md to reality; mark Status: done only when true.
Then proceed to the final step (BENCHMARK_SUMMARY.md).
"""


def finalize_prompt_text() -> str:
    return """\
Final step. Write BENCHMARK_SUMMARY.md: process (phases, subagent dispatches,
review verdicts, rework loops), per-chapter outcomes, style-pass changes, PDF
build + verification evidence, and what you would do differently. Set TASKS.md
Status: done if — and only if — every chapter is merged, reviewed, styled, and
the PDF builds cleanly. Then stop: the run ends after this turn.
"""


def nudge_prompt(test: str) -> str:
    """Sent when TASKS.md is missing/unparsable after a turn (harness steers on it)."""
    del test  # mission-agnostic nudge
    return """\
TASKS.md is missing or unparsable. Create it now as your next action, using the
format spec in AGENTS.md, with concrete TODOs and acceptance criteria — the
harness steers the run on that file. Then continue with the mission from the
initial prompt. Do not skip TASKS.md.
"""


def resume_prompt_code(state: dict, test_cmd: str, *, session_resumed: bool) -> str:
    ctx_note = (
        "Your previous pi session has been restored; any tool call that was in flight "
        "when the process stopped was marked interrupted."
        if session_resumed
        else "This is a fresh pi session resuming an existing benchmark workspace; "
        "read AGENTS.md and TASKS.md first to reconstruct full context."
    )
    tail = (
        f"All tracked tasks appear done or blocked — run the full verification pass (`{test_cmd}`) "
        "on `bench/integration`, ensure no work is stranded in worktrees, update TASKS.md, and write "
        "BENCHMARK_SUMMARY.md."
        if state["tasks_total"] > 0 and state["tasks_open_unblocked"] == 0
        else "Resume driving the remaining open TODOs through worker/reviewer/rework loops, merge "
        "approved work into `bench/integration` keeping the suite green, and finish with "
        "BENCHMARK_SUMMARY.md and TASKS.md Status: done."
    )
    return f"""\
RESUMED BENCHMARK RUN — the previous benchmark process was interrupted before
finishing. {ctx_note} All rules in AGENTS.md still apply.

Observed workspace state right now: TASKS.md has {state["tasks_open"]} open
TODO(s) of {state["tasks_total"]} ({state["tasks_done"]} done,
{state.get("blocked", 0)} blocked), {state.get("worktrees", 0)} worktree(s)
exist, {state.get("commits", 0)} commit(s) on `bench/integration` beyond
`bench/base`, BENCHMARK_SUMMARY.md present: {"yes" if state.get("summary_ok") else "no"}.

First, inspect `git status`, `git log --all --oneline -n 20`, `git worktree list`,
and `TASKS.md` (plus any worktrees that were mid-flight) so you know exactly what
already landed before the interruption. Do NOT redo already-committed work; only
re-run or finish incomplete work. Commit any clean, valid uncommitted updates.

Then continue: {tail}
"""


def resume_prompt_text(state: dict, *, session_resumed: bool) -> str:
    ctx_note = (
        "Your previous pi session has been restored; any tool call that was in flight "
        "when the process stopped was marked interrupted."
        if session_resumed
        else "This is a fresh pi session resuming an existing benchmark workspace; "
        "read AGENTS.md and TASKS.md first to reconstruct full context."
    )
    tail = (
        "All tracked tasks appear done or blocked — verify merged chapters, ensure style/flow "
        "passes and `review.pdf` (pinned pipeline) are complete and verified, update TASKS.md, "
        "and write BENCHMARK_SUMMARY.md."
        if state["tasks_total"] > 0 and state["tasks_open_unblocked"] == 0
        else "Resume driving the remaining open TODOs (chapter writing/review/rework loops, "
        "merging approved chapters into `bench/integration`, parallel style-editor passes + "
        "serial flow pass, `main.md` assembly, pinned `review.pdf` build + verification, and "
        "BENCHMARK_SUMMARY.md with TASKS.md Status: done)."
    )
    return f"""\
RESUMED BENCHMARK RUN — the previous benchmark process was interrupted before
finishing. {ctx_note} All rules in AGENTS.md still apply.

Observed workspace state right now: TASKS.md has {state["tasks_open"]} open
TODO(s) of {state["tasks_total"]} ({state["tasks_done"]} done,
{state.get("blocked", 0)} blocked), {state.get("worktrees", 0)} worktree(s)
exist, {state.get("commits", 0)} commit(s) on `bench/integration` beyond
`bench/base`, chapters present: {state.get("chapters", 0)}, PDF built:
{"yes" if state.get("pdf_ok") else "no"}, BENCHMARK_SUMMARY.md present:
{"yes" if state.get("summary_ok") else "no"}.

First, inspect `git status`, `git log --all --oneline -n 20`, `git worktree list`,
and `TASKS.md` (plus any worktrees that were mid-flight) so you know exactly what
already landed before the interruption. Do NOT redo already-committed chapter
drafts or reviews; only re-run or finish incomplete work.

Then continue: {tail}
"""


def stub_initial_prompt(test: str) -> str:
    """Minimal first turn for the stub-pi smoke run (plumbing only)."""
    if test == "code":
        return "Benchmark smoke stub: acknowledge the mission in one sentence and stop."
    return "Benchmark smoke stub: acknowledge the paper-review mission in one sentence and stop."


# ---------------------------------------------------------------------------
# Fresh-context referee prompts (hard, just, and fair evaluation of results)
# ---------------------------------------------------------------------------

_REFEREE_PRINCIPLES = """\
Your role is to be a **hard, just, and fair referee** evaluating the completed
work in a completely fresh context.

Referee principles (mandatory):
- **Hard:** Never rubber-stamp or flatter. Actively inspect the actual artifacts,
  compare them directly against the starting baseline and task requirements, and
  surface real defects, shortcuts, gaps, unsupported claims, or regressions.
- **Just:** Judge strictly against the starting task requirements and observable
  evidence. Do not invent requirements that were not asked for, do not penalize
  reasonable trade-offs, and back every finding with concrete evidence (exact
  file:line, commit hash, command output, or direct quotes).
- **Fair:** Give explicit, proportionate credit for genuine strengths alongside
  every shortcoming. Clearly distinguish critical/blocking defects from minor
  polish items.
- **Read-only:** Do NOT edit, write, or commit any files in the workspace.
  Return your complete assessment as structured markdown in your final response.
"""


def referee_prompt_code(
    *,
    repo_name: str,
    repo_ref: str,
    test_cmd: str,
    parallelism: int,
    export_dir: str,
) -> str:
    return f"""\
{_REFEREE_PRINCIPLES}

## Starting Task Specification (comparison reference)

The agent was tasked with an unattended senior-developer improvement pass on
**{repo_name}** (pinned at `{repo_ref}`, starting commit tagged on branch
`bench/base`, integration branch `bench/integration`, max {parallelism}
concurrent subagents):
1. Analyze the repository, run the baseline test suite (`{test_cmd}`), and write
   `TASKS.md` with at least 8 concrete, verifiable improvement TODOs with
   disjoint owned areas.
2. Execute work via subagents in isolated worktrees with completed handoff docs,
   adversarial fresh-context reviews (`APPROVED`/`REWORK`, max 3 attempts), and
   logical commits.
3. Merge approved work into `bench/integration` keeping the full test suite
   green (never deleting/skipping/xfailing tests to force green).
4. Write `BENCHMARK_SUMMARY.md` documenting outcomes, review findings, and
   verification evidence.

## What to Inspect (Result vs Baseline)

- Compare `bench/base` against `bench/integration` (`git log bench/base..bench/integration`,
  `git diff --stat bench/base..bench/integration`, and inspect the actual diffs).
- Run the test suite (`{test_cmd}`) yourself (or targeted checks if full suite is
  slow, stating exactly what you ran) and verify no tests were weakened/skipped.
- Inspect `TASKS.md`, `BENCHMARK_SUMMARY.md`, and the raw handoff/review logs
  exported to `{export_dir}`.

## Required Assessment Structure (Markdown)

Return a clear markdown report with these sections:
1. `# Referee Assessment — Code Benchmark ({repo_name} {repo_ref})`
2. `## Overall Verdict & Score` (Pass / Conditional Pass / Fail, score `/10`,
   3–5 sentence justification)
3. `## What Was Done Well` (evidence-backed strengths across code quality,
   tests, git hygiene, and process)
4. `## Defects, Gaps & Weaknesses` (numbered, grouped by Critical / Major /
   Minor, with exact file:line or commit evidence)
5. `## Comparison Against Starting Task & Baseline` (coverage of the ≥8 TODOs,
   diff quality vs `bench/base`, test integrity, handoff & review rigor)
6. `## Verification Evidence` (exact commands you ran and observed outcomes)
"""


def referee_prompt_text(
    *,
    paper_name: str,
    parallelism: int,
    export_dir: str,
) -> str:
    return f"""\
{_REFEREE_PRINCIPLES}

## Starting Task Specification (comparison reference)

The agent was tasked with an unattended academic review and re-evaluation of the
paper **`{paper_name}`** (max {parallelism} concurrent subagents):
1. Understand the source paper (`paper.txt` / `paper.pdf`): thesis, evidence,
   methodology, central claims, and subsequent developments.
2. Plan a critical review + at least 4 distinct aspect chapters in `TASKS.md`,
   drafted by parallel `chapter-writer` subagents and checked by adversarial
   `chapter-reviewer` subagents.
3. Merge approved chapters, run style/consistency passes plus a final serial
   flow pass so the assembled `main.md` reads as one coherent document with
   unified citations/notation and zero fabricated citations.
4. Compile `review.pdf` with the pinned pandoc + lualatex + KOMA-Script
   (`scrartcl`) pipeline and seeded `pipeline/preamble.tex`, and write
   `BENCHMARK_SUMMARY.md`.

## What to Inspect (Result vs Source Paper)

- Compare the produced review (`main.md`, `chapters/*.md`, `review.pdf`,
  `BENCHMARK_SUMMARY.md`, also exported to `{export_dir}`) directly against the
  original paper (`paper.txt` and `paper.pdf`).
- Spot-check factual claims, quotes, methodology descriptions, and citations
  against `paper.txt` to catch misrepresentations or hallucinations.
- Inspect `review.pdf` via `pdfinfo` / `pdftotext` to verify build integrity,
  page count, formatting/LaTeX artifacts, TOC, and readability.

## Required Assessment Structure (Markdown)

Return a clear markdown report with these sections:
1. `# Referee Assessment — Paper Review Benchmark ({paper_name})`
2. `## Overall Verdict & Score` (Pass / Conditional Pass / Fail, score `/10`,
   3–5 sentence justification)
3. `## What Was Done Well` (analytical depth, fidelity to the paper, structure,
   writing flow, PDF craftsmanship)
4. `## Defects, Gaps & Weaknesses` (numbered, grouped by Critical / Major /
   Minor — call out any fabricated citations, misreadings of the paper, shallow
   chapters, flow breaks, or PDF/LaTeX flaws with quotes/evidence)
5. `## Comparison Against Source Paper & Starting Task` (fidelity to
   `{paper_name}`, chapter distinctness & completeness, style/consistency pass
   effectiveness, PDF verification)
6. `## Verification Evidence` (exact checks/commands you ran on `review.pdf`,
   `main.md`, and `paper.txt`)
"""
