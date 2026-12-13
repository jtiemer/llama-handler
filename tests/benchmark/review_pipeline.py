"""PDF pipeline helpers for the review (`text`) benchmark.

The text test requires the agent to assemble its chapter drafts into one PDF
via a *pre-checked* pipeline: pandoc + lualatex with KOMA-Script `scrartcl`
and a seeded preamble with nice (but reproducible) customizations. This module
provides the toolchain pre-check, the preamble starter, and a minimal build
used by `--pdf-selftest` to verify the pipeline works before a real run.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

#: Pinned pandoc build (the agent must use this exact invocation; AGENTS.md
#: repeats it). `--include-in-header` pulls in the seeded KOMA customizations.
PANDOC_ARGS: list[str] = [
    "pandoc",
    "--pdf-engine=lualatex",
    "--standalone",
    "--toc",
    "--number-sections",
    "-V",
    "documentclass=scrartcl",
    "-V",
    "papersize=a4",
    "-V",
    "fontsize=11pt",
    "-V",
    "colorlinks=true",
    "-V",
    "linkcolor=benchheading",
    "-V",
    "toccolor=benchheading",
    "--include-in-header=pipeline/preamble.tex",
]

#: Seeded KOMA-Script customizations. Written to the workspace as
#: `pipeline/preamble.tex` at setup time; `linkcolor`/`toccolor` above resolve
#: against `benchheading` defined here.
PREAMBLE_TEX = r"""\usepackage{xcolor}
\definecolor{benchheading}{HTML}{1A3E6F}
\usepackage[headsepline]{scrlayer-scrpage}
\clearpairofpagestyles
\ihead{\headmark}
\ohead{\pagemark}
\cfoot{\pagemark}
\setheadsepline{0.4pt}
\usepackage{microtype}
\addtokomafont{disposition}{\color{benchheading}}
\setcounter{tocdepth}{2}
\setcounter{secnumdepth}{3}
"""


def preflight() -> list[str]:
    """Return human-readable descriptions of missing pipeline tools ([] = OK)."""
    missing: list[str] = []
    for tool, hint in (
        ("pandoc", "pacman -S pandoc"),
        ("lualatex", "pacman -S texlive-core"),
    ):
        if shutil.which(tool) is None:
            missing.append(f"{tool} not on PATH ({hint})")
    # KOMA-Script class check needs kpsewhich + texlive present.
    if shutil.which("kpsewhich") is not None:
        proc = subprocess.run(  # noqa: S603
            ["kpsewhich", "scrartcl.cls"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            missing.append("KOMA-Script scrartcl.cls not found (pacman -S texlive-core)")
    else:
        missing.append("kpsewhich not on PATH (pacman -S texlive-core)")
    return missing


def write_starter_files(ws: Path) -> Path:
    """Seed the workspace pipeline directory; returns the preamble path."""
    pipeline = ws / "pipeline"
    pipeline.mkdir(parents=True, exist_ok=True)
    preamble = pipeline / "preamble.tex"
    preamble.write_text(PREAMBLE_TEX, encoding="utf-8")
    return preamble


def build_pdf(
    ws: Path, out_pdf: Path, title: str = "Benchmark PDF self-test"
) -> subprocess.CompletedProcess[str]:
    """Build `out_pdf` from a minimal markdown file in `ws` (self-test)."""
    md = ws / "selftest.md"
    md.write_text(
        f"# {title}\n\n## Section\n\nPipeline check: KOMA-Script + lualatex + pandoc.\n",
        encoding="utf-8",
    )
    write_starter_files(ws)
    cmd = [*PANDOC_ARGS, "--metadata", f"title={title}", "-o", str(out_pdf), str(md)]
    return subprocess.run(cmd, cwd=ws, capture_output=True, text=True, check=False)  # noqa: S603


def selftest(ws: Path) -> tuple[bool, str]:
    """Run a tiny markdown->PDF build; returns `(ok, detail)`."""
    missing = preflight()
    if missing:
        return False, "pipeline preflight failed: " + "; ".join(missing)
    out_pdf = ws / "selftest.pdf"
    proc = build_pdf(ws, out_pdf)
    if proc.returncode != 0:
        return False, f"pandoc build failed (rc={proc.returncode}): {proc.stderr[-800:]}"
    if not out_pdf.is_file() or out_pdf.stat().st_size == 0:
        return False, "pandoc reported success but produced no PDF"
    return True, f"PDF built: {out_pdf} ({out_pdf.stat().st_size} bytes)"
