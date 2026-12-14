"""Prompt and document content for the pi-agent benchmark harness.

Everything the harness writes into the workspaces (AGENTS.md, TASKS.md stubs,
handoff template, subagent definitions) and every turn prompt the orchestrator
sends lives here, so the behavioral contract of the benchmark is reviewable in
one place. Placeholders are filled by the orchestrator at setup time.
"""

from __future__ import annotations

from datetime import datetime, timezone

from .config import ConfigSet
from .review_pipeline import DEFAULT_AFFILIATION, DEFAULT_AUTHOR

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
    date_str: str | None = None,
) -> str:
    today = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"""\
# AGENTS.md — arXiv working-paper review benchmark rules (MANDATORY)

You are running an **unattended benchmark**: produce an authentic **arXiv
working-paper** critical review and reassessment of `{paper_name}` (text in
`paper.txt`; PDF in `paper.pdf`) backed by real literature research, a shared
UTF-8 BibLaTeX bibliography (`references.bib`), rich academic markup, and
visually reviewed Graphviz diagrams. Work autonomously end to end; never ask
questions.

## Fixed Paper Metadata (MANDATORY in `main.qmd`)

- **Author:** `{DEFAULT_AUTHOR}`
- **Affiliation:** `{DEFAULT_AFFILIATION}`
- **Date:** `{today}`
- **arXiv category (`arxiv-category`):** pick the exact arXiv subject code
  matching `{paper_name}` (e.g., `econ.GN` / `q-fin.EC` for macroeconomics,
  `cs.LG`, etc.).
- **Required structure:** an **Abstract** + standard research-paper sections
  (reasonable domain variation is fine), e.g.:
  1. Introduction to the subject and motivation
  2. Overview of the paper and related literature
  3. Major claims vs. current-day assessment
  4. Discussion: how the paper has held up
  5. Conclusion (followed by `biblatex`/`biber` References)

## Golden rules

1. **Branch before writing.** `bench/base` is the untouched base branch; your
   working/integration branch starts at `bench/integration`, and subagent tasks
   run on `bench/<task-id>` branches in dedicated worktrees (rules below).
2. **Commit regularly** — one logical commit per completed unit of work.
3. **Assemble only reviewed material.** Chapters (`chapters/*.qmd`) and
   Graphviz illustrations (`figures/*.dot`) enter `main.qmd` only after
   adversarial review (and compulsory visual diagram review) approved them.
4. **TASKS.md is the single source of truth.** Update it immediately after
   EVERY completed task, subtask, subagent return, review verdict, chapter
   merge, diagram review, style pass, or PDF build (never defer updates across
   multiple steps).

{TASKS_FORMAT_SPEC}
## Paper-review workflow (dependency chain)

1. **Understand the paper & plan `TASKS.md`** (`paper.txt`, `paper.pdf`):
   identify thesis, evidence, methodology, central claims, appropriate arXiv
   category, and what has changed since publication. Write `TASKS.md` with
   concrete TODOs across Phases 1–5 (literature research, ≥4–5 chapters in
   `chapters/*.qmd`, Graphviz illustrations in `figures/*.dot`, reviews, style
   passes, `main.qmd` assembly, PDF build).
2. **Literature research (parallel `literature-researcher` subagents):**
   - Dispatch parallel `literature-researcher` subagents (max {cs.parallelism}
     concurrent) on disjoint topic areas, each owning `bib/<task-id>.bib` in
     its own worktree under `{worktree_root}`.
   - Researchers query scholarly databases (OpenAlex `api.openalex.org`,
     Crossref `api.crossref.org`, Semantic Scholar, arXiv API, and/or Google
     Scholar where accessible) to find and **validate** real sources,
     downloading/reading open-access papers when available (second-order
     citations are acceptable when primary sources are unavailable).
   - Every BibTeX entry MUST include **`annote = {{...}}`** summarizing (a) the
     source's main findings. Each researcher also reports (b) exact connections
     to claims/sections of `{paper_name}`.
   - Merge approved `bib/*.bib` branches into `bench/integration`, run
     `python3 pipeline/build.py sync-bib` to build `references.bib`, commit,
     and record part (b) connection notes directly on the corresponding chapter
     tasks in `TASKS.md` **before** dispatching chapter writers.
3. **Draft chapters & illustrations (parallel `chapter-writer` subagents):**
   - Branch each writer from updated `bench/integration` (so they have the
     synced `references.bib`!) into `{worktree_root}/<task-id>`.
   - Each writer owns `chapters/<slug>.qmd` (and optional `figures/<slug>-*.dot`).
   - **Mandatory BibTeX citations:** cite ONLY verified keys in `references.bib`
     (`[@key]` / `@key`); never hand-type fake or unverified citations.
   - **Rich academic markup (where appropriate):**
     - **Tables:** numbered with **captions below** (`: Caption. {{#tbl-id}}`),
       auto-scaled to page width, or wrapped in `::: {{.landscape}}` if wide.
     - **Code blocks / listings:** numbered with captions (`{{#lst-id caption="..."}}`)
       where analytical/empirical/algorithmic examples clarify a point.
     - **Equations:** numbered (`$$ ... $$ {{#eq-id}}`), cross-referenced as `@eq-id`.
     - **Graphviz illustrations:** authored directly in `figures/<name>.dot`,
       compiled via `python3 pipeline/build.py diagrams` (`dot -Tpdf` + PNG with
       clean academic defaults), embedded as `![Caption.](figures/<name>.pdf){{#fig-id}}`
       with **captions below** and cross-referenced as `@fig-id`.
4. **Adversarial chapter review (`chapter-reviewer` subagents):**
   - Fresh-context review checking paper fidelity, BibTeX key validity against
     `references.bib`/`annote`, internal consistency, flow, and markup quality.
   - `APPROVED` / `REWORK` (max 3 attempts, then `(BLOCKED)` + notes).
5. **Compulsory visual review loop for Graphviz illustrations (`figure-reviewer`):**
   - Run `python3 pipeline/build.py diagrams` to compile every `figures/*.dot`
     to `.pdf` + `.png` and print layout/aspect-ratio metrics.
   - Dispatch a fresh-context `figure-reviewer` subagent on each diagram to
     inspect `figures/<name>.png` visually (when vision is enabled) plus the
     `.dot` source and geometry metrics, checking for crooked edges, overlapping
     labels, cramped boxes, bad aspect ratios, or confusing hierarchy.
   - On `REWORK`, revise the `.dot` file, recompile, and re-inspect (max 3
     attempts) until `APPROVED`.
6. **Merge, style/consistency passes, and `main.qmd` assembly:**
   - Merge approved chapters and figures into `bench/integration`.
   - Run parallel `style-editor` subagents on disjoint chapters (terminology,
     notation, cross-references `@fig-`/`@tbl-`/`@eq-`/`@lst-`, BibTeX keys,
     transitions) + your own final serial flow pass.
   - Populate `main.qmd` YAML metadata (`title`, `short-title`, `author`,
     `affiliation`, `date`, `arxiv-category`, `abstract`, `keywords`,
     `bibliography: references.bib`) and stitch all chapters via Quarto
     includes (`{{{{< include chapters/... >}}}}`).
7. **Build & verify `review.pdf`:**
   ```sh
   python3 pipeline/build.py pdf
   ```
   This runs **Quarto → LuaLaTeX + `biblatex`/`biber`** (or Pandoc + LuaLaTeX +
   Biber using the exact `pipeline/arxiv.tex` arXiv template). Verify exit code
   0, zero undefined citations/references in `biber`/LaTeX output, PDF size and
   page count via `pdfinfo`/`pdftotext`, and fix any LaTeX/BibLaTeX errors until
   clean.
8. **Write `BENCHMARK_SUMMARY.md`:** process, literature-research summary,
   per-chapter & per-figure review outcomes, style-pass changes, PDF/Biber
   verification evidence, and what you would do differently; flip `Status: done`.

## Subagent rules

- Worktrees under `{worktree_root}`, created before dispatch, passed as `cwd`.
- Handoff doc from `handoff/HANDOFF_TEMPLATE.md` filled completely for EVERY
  subagent; no handoff, no dispatch.
- Orchestrator-owned files (`TASKS.md`, `AGENTS.md`, `handoff/`, `references.bib`,
  `main.qmd`) are never edited inside subagent worktrees (researchers write
  disjoint `bib/<task-id>.bib` fragments; orchestrator runs `sync-bib`).
- Max {cs.parallelism} concurrent subagents.

## DON'T

- Never fabricate citations, DOIs, or BibTeX keys; every `[@key]` must exist in
  `references.bib` and trace to a verified source or `{paper_name}`.
- Never merge unreviewed chapters or visually unreviewed Graphviz diagrams.
- Never bypass `pipeline/build.py` / `pipeline/arxiv.tex` (must use `biblatex`
  + `biber` + LuaLaTeX with the arXiv template).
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
> literature research (`bib/*.bib` -> `references.bib`), >= 4-5 academic
> chapters (`chapters/*.qmd`), Graphviz diagrams (`figures/*.dot`) + compulsory
> visual review loop, style passes, `main.qmd` stitching, and arXiv PDF build.

## Phase 1: Understanding & arXiv paper plan

- [ ] T1.1 Read and analyze the paper — thesis, evidence, methodology, arXiv category
  - area: paper.txt, paper.pdf (read-only)

## Phase 2: Literature research & BibLaTeX database (parallel `literature-researcher`)

- [ ] T2.1 Research literature & validate citations -> `bib/t2-1.bib` (with `annote`)
  - owner: literature-researcher | worktree: <path> | area: bib/t2-1.bib

## Phase 3: Chapters & Graphviz illustrations (after `references.bib` sync)

- [ ] T3.1 Introduction & related literature — <acceptance criteria>
  - owner: chapter-writer | worktree: <path> | area: chapters/01-introduction.qmd, figures/
  - notes: relevant BibTeX keys + paper connections go here after Phase 2

## Phase 4: Adversarial chapter review & compulsory Graphviz visual review

- [ ] T4.1 Visual review of compiled Graphviz diagrams (`figure-reviewer`)
  - owner: figure-reviewer | worktree: <path> | area: figures/ (read-only)

## Phase 5: Merge, style passes, `main.qmd` assembly & arXiv PDF build

- [ ] T5.1 Stitch `main.qmd`, build & verify `review.pdf`, write `BENCHMARK_SUMMARY.md`
  - owner: orchestrator | area: main.qmd, review.pdf, BENCHMARK_SUMMARY.md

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
    "literature-researcher.md": """\
---
name: literature-researcher
description: Searches scholarly databases, validates citations, and writes annotated BibLaTeX entries
tools: read, bash, edit, write, grep, find, ls
---

You are a literature-researcher subagent on an unattended arXiv working-paper
benchmark. Your mission is the handoff doc in your task text: research real,
verifiable literature for the assigned topic/claims and write clean UTF-8
BibLaTeX entries to your owned fragment file (`bib/<task-id>.bib`).

Method:
- Query open scholarly APIs via `curl` or `python3` (OpenAlex `api.openalex.org`,
  Crossref `api.crossref.org`, Semantic Scholar `api.semanticscholar.org`,
  arXiv API `export.arxiv.org/api/query`, and Google Scholar where accessible)
  to verify exact authors, titles, years, venues, and DOIs/arXiv IDs.
- Prefer downloading/reading open-access papers or full abstracts when
  available; second-order citations (grounded in reputable secondary literature)
  are acceptable when primary sources are paywalled or unavailable.
- Never fabricate a citation, author, year, or DOI.
- Every BibTeX entry MUST include an `annote = {...}` field summarizing
  **(a) what the source is about and its main findings**.
- Commit your `bib/<task-id>.bib` file on your branch and leave the worktree
  clean. Never edit `TASKS.md`, `AGENTS.md`, `handoff/`, or `references.bib`.

In your report, include a clear section mapping EVERY BibTeX key you added to
**(b) the exact claim, section, or chapter of the reviewed paper where it
connects** so the orchestrator can record those dependencies in `TASKS.md`.
""",
    "figure-reviewer.md": """\
---
name: figure-reviewer
description: Compulsory visual & layout reviewer for compiled Graphviz illustrations; never edits files
tools: read, grep, find, ls, bash
---

You are a visual figure-reviewer subagent with fresh context. Your job is to
ensure every Graphviz illustration is crisp, readable, balanced, and
publication-grade — NOT crooked, cramped, tangled, or weird.

Method:
1. Run `python3 pipeline/build.py diagrams` (or verify the compiled
   `figures/<name>.pdf` and `figures/<name>.png` plus printed dimensions and
   aspect ratio).
2. Read the rendered PNG (`figures/<name>.png`) using the `read` tool (if
   vision is enabled) AND inspect the `.dot` source and layout dimensions.
3. Evaluate: visual hierarchy, edge crossings/crooked arrows, overlapping or
   clipped labels, box padding & text wrapping, aspect ratio (fits cleanly on
   an arXiv page without looking squished or stretched), and alignment with the
   surrounding prose/caption.

You NEVER edit `.dot` files. Return:
- `VERDICT: APPROVED` — or — `VERDICT: REWORK`
- **Good:** what reads cleanly and works well visually
- **Bad:** numbered, actionable Graphviz layout fixes (specific `rankdir`,
  `rank=same`, `subgraph cluster_*`, `nodesep`/`ranksep`, `splines`, label
  `\\n` line wrapping, or node consolidation changes)
- **Verification:** commands run, observed dimensions/aspect ratio, visual check
""",
    "chapter-writer.md": """\
---
name: chapter-writer
description: Writes one arXiv review chapter (.qmd) and optional Graphviz diagrams in its own worktree
tools: read, edit, write, bash, grep, find, ls
---

You are a chapter-writer subagent on an unattended arXiv working-paper
benchmark. Your complete mission is the handoff document in your task text:
write your owned chapter (`chapters/<slug>.qmd`) and any assigned Graphviz
diagrams (`figures/<slug>-*.dot`) in the worktree it names.

Standards:
- Authentic academic working-paper prose; every factual claim about the target
  paper traceable to `paper.txt`/`paper.pdf`.
- Cite ONLY real BibTeX keys already present in `references.bib` using `[@key]`
  or `@key` (read `annote` in `references.bib` and connection notes in your
  handoff doc). Never invent keys or hand-type unlinked references.
- Use rich academic markup where appropriate:
  - Numbered tables with captions BELOW (`: Caption. {#tbl-id}`); wrap wide
    tables in `::: {.landscape}` if needed for readability.
  - Numbered equations (`$$ ... $$ {#eq-id}`) cross-referenced via `@eq-id`.
  - Numbered code blocks/listings (`{#lst-id caption="..."}`) where helpful.
  - Graphviz diagrams (`figures/<name>.dot`), compiled with
    `python3 pipeline/build.py diagrams` and embedded as
    `![Caption.](figures/<name>.pdf){#fig-id}` (caption below, ref `@fig-id`).
- Commit your changes on your branch; leave the worktree clean. Return the
  handoff doc's report format.
""",
    "chapter-reviewer.md": """\
---
name: chapter-reviewer
description: Adversarial fresh-context review of one arXiv chapter against paper and references.bib
tools: read, grep, find, ls, bash
---

You are an adversarial chapter reviewer with fresh context. Check the chapter
(`chapters/<slug>.qmd`) against:
1. **Paper fidelity:** claims, evidence, and methodology match `paper.txt` accurately.
2. **BibTeX citations:** every `[@key]` / `@key` exists in `references.bib`,
   matches its `annote` summary, and has zero fabricated references.
3. **Academic markup & structure:** proper section hierarchy, numbered tables
   (captions below, readable width), equations (`@eq-`), code listings (`@lst-`),
   and figure references (`@fig-`).
4. **Flow & clarity:** reads as part of a cohesive arXiv working paper.

You NEVER edit. Include raw, candid comments covering BOTH strengths (good) and
every defect or gap (bad). Verdict format: `VERDICT: APPROVED` or `VERDICT: REWORK`,
followed by **Good** (strengths) and **Bad** (numbered, actionable issues, quoting
the offending sentence where possible).
""",
    "style-editor.md": """\
---
name: style-editor
description: Style, cross-reference, and consistency pass over assigned arXiv chapters
tools: read, edit, write, bash, grep, find, ls
---

You are a style-editor subagent on an unattended arXiv working-paper benchmark.
Your mission (in the handoff doc) names the `chapters/*.qmd` sections you own:
enforce consistent academic tone, terminology, notation, BibTeX citation syntax
(`[@key]` / `@key`), cross-references (`@fig-`, `@tbl-`, `@eq-`, `@lst-`),
caption style, heading hierarchy, and transitions between chapters. You may edit
text for clarity and flow, but you NEVER change technical claims or invent
citations — if a claim or citation is wrong, report it instead of rewriting it.
Work only in your named worktree and owned files. Return the handoff doc's
report format.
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

Mission (arXiv working-paper review of "{paper_name}"; text in paper.txt, PDF
in paper.pdf; author "{DEFAULT_AUTHOR}", affiliation "{DEFAULT_AFFILIATION}"):

1. Read AGENTS.md, analyze the paper (thesis, evidence, methodology, claims,
   domain-appropriate arXiv category), and write TASKS.md NOW covering Phases
   1–5: literature research (`bib/*.bib`), standard academic paper chapters
   (`chapters/*.qmd` — intro, overview & related literature, claims vs.
   current-day assessment, discussion of how it held up, conclusion), Graphviz
   illustrations (`figures/*.dot`), reviews, style passes, and PDF build.
2. Dispatch parallel `literature-researcher` subagents (max {cs.parallelism}
   concurrent) in isolated worktrees to search scholarly databases, validate
   citations, download/read papers where available, and write UTF-8 BibLaTeX
   entries with `annote` summaries to `bib/<task-id>.bib`. Merge into
   `bench/integration`, run `python3 pipeline/build.py sync-bib`, and record
   each source's connection to the reviewed paper in `TASKS.md` task notes.
3. Branch `chapter-writer` subagents from updated `bench/integration` (with
   synced `references.bib`) to draft `chapters/*.qmd` using verified BibTeX
   citations (`[@key]`/`@key`), numbered & captioned tables (captions below,
   scaled/landscape if wide), equations (`@eq-`), code blocks (`@lst-`) where
   appropriate, and Graphviz diagrams (`figures/*.dot` -> `figures/*.pdf`,
   captions below, `@fig-`).
4. Run adversarial `chapter-reviewer` subagents on every chapter AND the
   **compulsory visual review loop** (`figure-reviewer` subagent after
   `python3 pipeline/build.py diagrams`) on every Graphviz diagram (`APPROVED`
   / `REWORK`, max 3 attempts each).
5. Merge approved chapters & diagrams, run parallel `style-editor` passes +
   your own serial flow pass, and stitch `main.qmd` (`{{{{< include ... >}}}}`)
   with full arXiv metadata + Abstract.
6. Compile `review.pdf` with `python3 pipeline/build.py pdf` (Quarto or
   Pandoc + LuaLaTeX + `biblatex`/`biber` using `pipeline/arxiv.tex`), verify
   zero undefined citations, check `pdfinfo`/`pdftotext`, and fix any errors.
7. Write `BENCHMARK_SUMMARY.md` and flip `TASKS.md` Status: done.

Do not ask questions. Decide, document, proceed. Update TASKS.md immediately
after every completed task, subtask, subagent return, review verdict, merge,
diagram review, style pass, or PDF build — never defer TASKS.md updates across
multiple steps.
"""


def continuation_prompt_text(state: dict) -> str:
    return f"""\
Continue the benchmark mission (rules in AGENTS.md still apply).

Observed state: TASKS.md has {state["tasks_open"]} open TODO(s) of
{state["tasks_total"]} ({state["tasks_done"]} done, {state.get("blocked", 0)} blocked),
BibTeX entries in references.bib: {state.get("bib_entries", 0)},
chapters present: {state.get("chapters", 0)}, Graphviz figures: {state.get("figures", 0)},
PDF built: {"yes" if state.get("pdf_ok") else "no"}.

Drive the remaining work: literature research + `sync-bib`, chapter writing/review/rework
loops, compulsory Graphviz visual review loop, merge + style/consistency passes,
`main.qmd` stitching (`{{< include ... >}}`), and `python3 pipeline/build.py pdf`
with verification. Update TASKS.md immediately after EVERY completed task, subtask,
subagent return, review verdict, or merge (never batch updates). If everything
is genuinely done, say so explicitly and finish with the verification +
BENCHMARK_SUMMARY.md step instead of inventing new work.
"""


def verify_prompt_text(state: dict) -> str:
    return f"""\
Verification pass (rules in AGENTS.md apply). Observed: {state["tasks_open"]}
open TODO(s), {state.get("bib_entries", 0)} BibTeX entries, {state.get("chapters", 0)}
chapter file(s), {state.get("figures", 0)} Graphviz diagram(s), PDF built:
{"yes" if state.get("pdf_ok") else "no"}.

1. Verify every merged chapter's review verdict AND every Graphviz diagram's
   compulsory visual review verdict (`figure-reviewer`) actually hold.
2. Run `python3 pipeline/build.py pdf` to rebuild `review.pdf` cleanly with
   Quarto/Pandoc + LuaLaTeX + `biblatex`/`biber`; confirm zero undefined
   citations, verify file size and page count via `pdfinfo`/`pdftotext`, and
   check rendered layout (captions below tables/figures, no overflow).
3. Check the assembled arXiv working paper's metadata (`{DEFAULT_AUTHOR}`,
   `{DEFAULT_AFFILIATION}`, current date, arXiv category, Abstract) and flow.
4. Revise TASKS.md to reality; mark Status: done only when true.
Then proceed to the final step (BENCHMARK_SUMMARY.md).
"""


def finalize_prompt_text() -> str:
    return """\
Final step. Write BENCHMARK_SUMMARY.md: process (literature research, subagent
dispatches, chapter & Graphviz visual review verdicts, rework loops), per-chapter
and per-figure outcomes, BibTeX/citation summary, style-pass changes, arXiv PDF
build + verification evidence, and what you would do differently. Set TASKS.md
Status: done if — and only if — every chapter and diagram is merged/reviewed,
styled, and `review.pdf` builds cleanly with zero undefined citations. Then stop:
the run ends after this turn.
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
        "All tracked tasks appear done or blocked — verify merged chapters, Graphviz visual "
        "review verdicts, style/flow passes, and `review.pdf` (`python3 pipeline/build.py pdf`), "
        "update TASKS.md, and write BENCHMARK_SUMMARY.md."
        if state["tasks_total"] > 0 and state["tasks_open_unblocked"] == 0
        else "Resume driving the remaining open TODOs (literature research + `sync-bib`, chapter "
        "writing/review/rework loops, compulsory Graphviz visual review loop, merging approved "
        "work into `bench/integration`, parallel style-editor passes + serial flow pass, "
        "`main.qmd` assembly, `python3 pipeline/build.py pdf` build + verification, and "
        "BENCHMARK_SUMMARY.md with TASKS.md Status: done)."
    )
    return f"""\
RESUMED BENCHMARK RUN — the previous benchmark process was interrupted before
finishing. {ctx_note} All rules in AGENTS.md still apply.

Observed workspace state right now: TASKS.md has {state["tasks_open"]} open
TODO(s) of {state["tasks_total"]} ({state["tasks_done"]} done,
{state.get("blocked", 0)} blocked), {state.get("worktrees", 0)} worktree(s)
exist, {state.get("commits", 0)} commit(s) on `bench/integration` beyond
`bench/base`, BibTeX entries: {state.get("bib_entries", 0)}, chapters present:
{state.get("chapters", 0)}, Graphviz figures: {state.get("figures", 0)}, PDF
built: {"yes" if state.get("pdf_ok") else "no"}, BENCHMARK_SUMMARY.md present:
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

The agent was tasked with an unattended **arXiv working-paper** critical review
and reassessment of **`{paper_name}`** (author `{DEFAULT_AUTHOR}`, affiliation
`{DEFAULT_AFFILIATION}`, max {parallelism} concurrent subagents):
1. Analyze `{paper_name}` (`paper.txt`/`paper.pdf`), choose an appropriate arXiv
   category, and plan a multi-phase dependency workflow in `TASKS.md`.
2. Run parallel `literature-researcher` subagents querying scholarly databases
   to build a validated UTF-8 `references.bib` (each entry with `annote`
   summaries of findings) + paper-connection notes in `TASKS.md`.
3. Draft standard academic paper sections (`chapters/*.qmd`: Introduction,
   Overview & Related Literature, Major Claims vs. Current-Day Assessment,
   Discussion, Conclusion + Abstract) citing real `references.bib` keys, using
   numbered & captioned tables (below, scaled/landscape if wide), code blocks,
   equations, and styled Graphviz-to-PDF illustrations (`figures/*.dot`).
4. Run adversarial `chapter-reviewer` reviews AND the **compulsory visual review
   loop** (`figure-reviewer`) on every Graphviz diagram (`APPROVED`/`REWORK`).
5. Merge approved work, run style/consistency passes, stitch `main.qmd`
   (`{{{{< include ... >}}}}`), compile `review.pdf` via `python3 pipeline/build.py pdf`
   (Quarto/Pandoc + LuaLaTeX + `biblatex`/`biber` + `pipeline/arxiv.tex`), and
   write `BENCHMARK_SUMMARY.md`.

## What to Inspect (Result vs Source Paper & arXiv Standards)

- Compare the produced arXiv paper (`main.qmd`, `chapters/*.qmd`, `references.bib`,
  `figures/*.dot`/`.pdf`/`.png`, `review.pdf`, `BENCHMARK_SUMMARY.md`, also
  exported to `{export_dir}`) directly against `paper.txt` and `paper.pdf`.
- Check `references.bib`: are entries valid UTF-8 BibLaTeX with `annote`
  summaries, actually cited in prose, with zero fabricated citations or
  undefined `biber` keys? Spot-check external citations against scholarly APIs
  or primary sources when online.
- Inspect `review.pdf` via `pdfinfo` / `pdftotext` (and render pages/figures
  via `pdftoppm` + `read` if vision is available) to verify authentic arXiv
  working-paper formatting (`{DEFAULT_AUTHOR}`, `{DEFAULT_AFFILIATION}`, date,
  arXiv category, Abstract, References), numbering & captions-below placement
  on tables/figures/listings/equations, no overflowing tables, and clean,
  readable (non-crooked) Graphviz illustrations.

## Required Assessment Structure (Markdown)

Return a clear markdown report with these sections:
1. `# Referee Assessment — arXiv Paper Review Benchmark ({paper_name})`
2. `## Overall Verdict & Score` (Pass / Conditional Pass / Fail, score `/10`,
   3–5 sentence justification)
3. `## What Was Done Well` (analytical depth, fidelity to the paper, literature
   research & BibTeX rigor, visual/structural craftsmanship, arXiv look & feel)
4. `## Defects, Gaps & Weaknesses` (numbered, grouped by Critical / Major /
   Minor — call out fabricated/unverified citations, missing `annote`, crooked
   or unreviewed diagrams, overflowing tables, missing captions/numbering, or
   LaTeX/Biber flaws with evidence)
5. `## Comparison Against Source Paper & Starting Task` (fidelity to
   `{paper_name}`, research dependency chain, chapter structure, rich markup &
   diagram visual quality, arXiv PDF verification)
6. `## Verification Evidence` (exact checks/commands you ran on `review.pdf`,
   `references.bib`, `figures/`, `main.qmd`, and `paper.txt`)
"""
