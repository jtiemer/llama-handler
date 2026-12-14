"""Configuration for the pi-agent benchmark harness.

A *config set* bundles the knobs that vary between benchmark sweeps; for now
there is exactly one (parallelism 4), per the 2026-12-13 decision. The script
loops over config sets and, within each set, runs the `code` test followed by
the `text` test, in sequence.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

#: Test order within one config set (user requirement: run in sequence).
TESTS_ORDER: tuple[str, ...] = ("code", "text")

_BENCH_DIR = Path(__file__).resolve().parent
#: Paper PDF for the text test. Lives next to the harness on disk but is
#: NOT tracked (repo .gitignore excludes *.pdf): place it manually or pass
#: --paper. The text test copies it into each run workspace.
DEFAULT_PAPER = _BENCH_DIR / "stiglitz-rethinking-macro-what-failed-and-how-to-fix-it.pdf"


def repo_name_from_url(url: str) -> str:
    """Human-readable repo name from a git URL or local path (last segment)."""
    name = url.rstrip("/").rsplit("/", 1)[-1]
    if ":" in name:
        name = name.rsplit(":", 1)[-1]
    return name.removesuffix(".git") or url


@dataclass(frozen=True)
class ConfigSet:
    """One benchmark configuration.

    `parallelism` is the maximum number of concurrent subagents; it drives
    ``PI_BENCH_MAX_CONCURRENCY`` for the vendored subagent extension and is
    stated in the prompts. `max_tasks` caps one parallel dispatch.
    """

    name: str
    parallelism: int
    max_tasks: int = 8


CONFIG_SETS: tuple[ConfigSet, ...] = (
    # Single set for now (user decision 2026-12-13): parallelism 4, matching
    # the Radiance server-side max-num-seqs. Add sets to run repeated sweeps.
    ConfigSet(name="p4", parallelism=4, max_tasks=8),
)


def config_set_by_name(name: str) -> ConfigSet:
    for cs in CONFIG_SETS:
        if cs.name == name:
            return cs
    known = ", ".join(cs.name for cs in CONFIG_SETS)
    raise SystemExit(f"error: unknown config set '{name}' (known: {known})")


@dataclass
class BenchmarkOptions:
    """Full harness configuration (CLI flags + env defaults)."""

    tests: tuple[str, ...] = TESTS_ORDER
    config_sets: tuple[str, ...] = ()  # empty -> all CONFIG_SETS
    pi_bin: str = "pi"
    base_url: str = "http://127.0.0.1:8080"
    model: str | None = None  # None -> discover via GET /v1/models
    thinking: str = "high"  # pi thinking level; the engine's chat template must accept it
    repo: str = "https://github.com/RDFLib/rdflib.git"
    repo_ref: str = "7.6.0"  # rdflib pinned to current release (2026-12-13)
    test_cmd: str = ".venv/bin/python -m pytest"  # code-test suite command
    shallow: int | None = None  # clone depth (smoke runs); None = full history
    paper: Path = DEFAULT_PAPER
    workspace_root: Path | None = None  # None -> <output_dir or cwd>/benchmark
    output_dir: Path | None = None  # None -> caller's current working directory
    metrics_dir: Path | None = None  # None -> llama_handler.common.DEFAULT_METRICS_DIR
    min_context_tokens: int = 150_000
    max_turns: int = 12
    turn_timeout_s: float = 4 * 3600.0
    stub_pi: bool = False
    skip_venv: bool = False  # smoke mode: no .venv creation for the code test
    skip_metrics: bool = False
    skip_referee: bool = False
    metrics_selftest: bool = False
    pdf_selftest: bool = False
    clean_workspace: bool = False
    keep_workspace: bool = False  # never delete and never prompt on success
    vision: bool | None = None  # None -> auto-detect from engine; True/False overrides models.json input
    offline: bool = False  # force --offline even for text benchmark (disables online literature lookup)
    resume: str | None = None  # run dir path or "latest" to resume an interrupted run
    resume_fresh_session: bool = False  # resume workspace with a fresh pi session
    python_version: str = "3.14"
    quiet: bool = False

    @classmethod
    def from_env(cls) -> BenchmarkOptions:
        """Apply environment overrides on top of the defaults."""
        opts = cls()
        if os.environ.get("PI_BIN"):
            opts.pi_bin = os.environ["PI_BIN"]
        if os.environ.get("BENCH_BASE_URL"):
            opts.base_url = os.environ["BENCH_BASE_URL"].rstrip("/")
        if os.environ.get("BENCH_MODEL"):
            opts.model = os.environ["BENCH_MODEL"]
        if os.environ.get("BENCH_THINKING"):
            opts.thinking = os.environ["BENCH_THINKING"]
        if os.environ.get("BENCH_WORKSPACE"):
            opts.workspace_root = Path(os.environ["BENCH_WORKSPACE"]).expanduser()
        if os.environ.get("BENCH_OUTPUT_DIR"):
            opts.output_dir = Path(os.environ["BENCH_OUTPUT_DIR"]).expanduser()
        if os.environ.get("BENCH_METRICS_DIR"):
            opts.metrics_dir = Path(os.environ["BENCH_METRICS_DIR"]).expanduser()
        if os.environ.get("BENCH_MIN_CONTEXT"):
            opts.min_context_tokens = int(os.environ["BENCH_MIN_CONTEXT"])
        if os.environ.get("BENCH_REPO_REF"):
            opts.repo_ref = os.environ["BENCH_REPO_REF"]
        if os.environ.get("BENCH_TEST_CMD"):
            opts.test_cmd = os.environ["BENCH_TEST_CMD"]
        if os.environ.get("BENCH_RESUME"):
            opts.resume = os.environ["BENCH_RESUME"]
        if os.environ.get("BENCH_VISION"):
            opts.vision = os.environ["BENCH_VISION"].strip().lower() in ("1", "true", "yes")
        if os.environ.get("BENCH_OFFLINE"):
            opts.offline = os.environ["BENCH_OFFLINE"].strip().lower() in ("1", "true", "yes")
        return opts
