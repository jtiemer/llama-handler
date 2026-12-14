"""arXiv working-paper PDF, BibLaTeX/Biber, Quarto, and Graphviz pipeline for the `text` benchmark.

Seeds every `text` workspace with:
- `pipeline/arxiv.tex`           — arXiv working-paper LaTeX template (LuaLaTeX + biblatex/biber,
                                   numbered figures/tables/equations/code listings, captions below,
                                   auto-scaled & landscape table support).
- `pipeline/arxiv-filters.lua`   — Pandoc Lua filter supporting Quarto-style `@fig-`/`@tbl-`/`@eq-`/
                                   `@lst-` cross-refs, `::: {.landscape}` rotated tables, captioned
                                   listings, and captions-below `adjustbox` tables.
- `pipeline/graphviz-defaults.dot` — Clean academic Graphviz styling defaults (used by `build.py`).
- `pipeline/build.py`            — Stdlib CLI (`diagrams`, `sync-bib`, `pdf`) that renders styled
                                   Graphviz PDFs + PNGs with layout heuristics, merges `bib/*.bib`
                                   into `references.bib`, and compiles `main.qmd` -> `review.pdf`
                                   via Quarto (when installed) or Pandoc + LuaLaTeX + Biber.
- `references.bib`, `main.qmd`, `figures/`, `bib/` starter scaffolding.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

#: Fixed benchmark author persona (issue #63).
DEFAULT_AUTHOR = "Donald DUCK"
DEFAULT_AFFILIATION = "McDuck University, Duckburg"

#: Clean, modern academic Graphviz defaults injected when compiling `figures/*.dot`.
GRAPHVIZ_DEFAULTS_DOT = """\
/* Clean academic Graphviz defaults (injected via pipeline/build.py; per-diagram overrides win) */
graph [
  fontname="Helvetica",
  fontsize=10,
  fontcolor="#1E293B",
  bgcolor="white",
  pad="0.25",
  nodesep="0.55",
  ranksep="0.65",
  splines="true",
  overlap="false"
];
node [
  shape="box",
  style="rounded,filled",
  fontname="Helvetica",
  fontsize=10,
  fontcolor="#0F172A",
  fillcolor="#F4F7FA",
  color="#1A3E6F",
  penwidth="1.2",
  margin="0.20,0.12"
];
edge [
  fontname="Helvetica",
  fontsize=9,
  fontcolor="#334155",
  color="#475569",
  penwidth="1.1",
  arrowsize="0.75"
];
"""

#: Standard arXiv working-paper LaTeX template (LuaLaTeX + biblatex/biber).
ARXIV_TEMPLATE_TEX = r"""\documentclass[11pt,a4paper]{article}

\usepackage[margin=2.54cm,headheight=15pt]{geometry}
\usepackage{fontspec}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{csquotes}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx}
\usepackage{float}
\usepackage{flafter}
\floatplacement{figure}{htbp}
\floatplacement{table}{htbp}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{tabularx}
\usepackage{adjustbox}
\usepackage{pdflscape}
\usepackage{xcolor}
\usepackage{listings}
\usepackage[labelfont=bf,font=small,skip=8pt]{caption}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{parskip}
\usepackage{hyperref}

\definecolor{arxivnavy}{HTML}{1A3E6F}
\definecolor{arxivmuted}{HTML}{475569}
\definecolor{codebg}{HTML}{F8FAFC}
\definecolor{codeborder}{HTML}{CBD5E1}
\definecolor{codekw}{HTML}{1A3E6F}
\definecolor{codestr}{HTML}{0F766E}
\definecolor{codecmt}{HTML}{64748B}

\hypersetup{
  colorlinks=true,
  linkcolor=arxivnavy,
  citecolor=arxivnavy,
  urlcolor=arxivnavy,
  pdfauthor={$if(author)$$author$$else$Donald DUCK$endif$},
  pdftitle={$if(title)$$title$$else$Working Paper$endif$}
}

\captionsetup[figure]{position=bottom,labelfont=bf,font=small}
\captionsetup[table]{position=bottom,labelfont=bf,font=small}
\captionsetup[lstlisting]{position=bottom,labelfont=bf,font=small}

\lstset{
  basicstyle=\ttfamily\footnotesize,
  backgroundcolor=\color{codebg},
  frame=single,
  framerule=0.5pt,
  rulecolor=\color{codeborder},
  keywordstyle=\color{codekw}\bfseries,
  stringstyle=\color{codestr},
  commentstyle=\color{codecmt}\itshape,
  numbers=left,
  numberstyle=\tiny\color{arxivmuted},
  numbersep=8pt,
  xleftmargin=1.8em,
  framexleftmargin=1.4em,
  breaklines=true,
  breakatwhitespace=true,
  captionpos=b,
  aboveskip=1em,
  belowskip=1em,
  showstringspaces=false,
  columns=flexible,
  keepspaces=true
}

\titleformat{\section}{\large\bfseries\color{arxivnavy}}{\thesection}{0.8em}{}
\titleformat{\subsection}{\normalsize\bfseries\color{arxivnavy}}{\thesubsection}{0.7em}{}
\titleformat{\subsubsection}{\normalsize\itshape\bfseries}{\thesubsubsection}{0.6em}{}

\usepackage[
  backend=biber,
  style=authoryear,
  sorting=nyt,
  maxbibnames=6,
  maxcitenames=2,
  uniquelist=false,
  doi=true,
  url=true,
  eprint=true
]{biblatex}
$for(bibliography)$
\addbibresource{$bibliography$}
$endfor$

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{%
  \footnotesize\scshape\color{arxivmuted}%
  $if(arxiv-category)$$arxiv-category$$else$Working Paper$endif$ \textperiodcentered\ Preprint%
}
\fancyhead[C]{\footnotesize\color{arxivmuted}$if(short-title)$$short-title$$else$$if(title)$$title$$endif$$endif$}
\fancyhead[R]{\footnotesize\color{arxivmuted}$if(date)$$date$$else$\today$endif$}
\fancyfoot[C]{\footnotesize\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\footrulewidth}{0pt}

\fancypagestyle{firstpage}{
  \fancyhf{}
  \fancyfoot[C]{\footnotesize\thepage}
  \renewcommand{\headrulewidth}{0pt}
  \renewcommand{\footrulewidth}{0pt}
}

\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\providecommand{\pandocbounded}[1]{#1}
\providecommand{\passthrough}[1]{#1}
\setkeys{Gin}{width=\linewidth,totalheight=0.82\textheight,keepaspectratio}

\begin{document}
\thispagestyle{firstpage}

\begin{center}
  {\footnotesize\scshape\color{arxivmuted} arXiv Working Paper%
  $if(arxiv-category)$ \textperiodcentered\ $arxiv-category$$endif$}\\[0.5em]
  \rule{\linewidth}{2pt}\\[0.9em]
  {\LARGE\bfseries $if(title)$$title$$else$Critical Literature Review$endif$\par}
  \vspace{0.6em}
  \rule{\linewidth}{0.6pt}\\[1.1em]
  {\large\bfseries $if(author)$$author$$else$Donald DUCK$endif$}\\[0.3em]
  {\normalsize\itshape $if(affiliation)$$affiliation$$else$McDuck University, Duckburg$endif$}\\[0.45em]
  {\small\color{arxivmuted} $if(date)$$date$$else$\today$endif$}
\end{center}

$if(abstract)$
\vspace{0.6em}
\begin{center}
  {\normalsize\bfseries Abstract}
\end{center}
\vspace{-0.4em}
\begin{quote}
  \small $abstract$
\end{quote}
$if(keywords)$
\begin{quote}
  \small\textbf{Keywords:} $for(keywords)$$keywords$$sep$, $endfor$
\end{quote}
$endif$
\vspace{0.5em}
$endif$

$body$

$if(bibliography)$
\clearpage
\printbibliography[heading=bibintoc,title={References}]
$endif$

\end{document}
"""

#: Pandoc Lua filter for Quarto-compatible cross-refs, captions-below scaled tables,
#: landscape blocks, numbered code listings, and `$$ ... $$ {#eq-...}` equations.
ARXIV_LUA_FILTER = r"""
local function latex_escape(s)
  local map = {
    ["\\"] = "\\textbackslash{}",
    ["{"] = "\\{",
    ["}"] = "\\}",
    ["$"] = "\\$",
    ["&"] = "\\&",
    ["#"] = "\\#",
    ["%"] = "\\%",
    ["_"] = "\\_",
    ["^"] = "\\textasciicircum{}",
    ["~"] = "\\textasciitilde{}",
  }
  return (s:gsub("[\\{}$&#%%_%^~]", map))
end

local function inlines_to_latex(inlines)
  local doc = pandoc.Pandoc({ pandoc.Plain(inlines) })
  local out = pandoc.write(doc, "latex", pandoc.WriterOptions({ cite_method = "biblatex" }))
  return (out:gsub("%s+$", ""))
end

local function cell_to_latex(cell)
  local doc = pandoc.Pandoc(cell.contents)
  local out = pandoc.write(doc, "latex", pandoc.WriterOptions({ cite_method = "biblatex" }))
  out = out:gsub("%s+$", ""):gsub("\n+", " ")
  return out
end

local function align_char(a)
  if a == pandoc.AlignRight then return "r" end
  if a == pandoc.AlignCenter then return "c" end
  return "l"
end

function Div(el)
  if el.classes:includes("landscape") then
    local out = { pandoc.RawBlock("latex", "\\begin{landscape}") }
    for _, blk in ipairs(el.content) do
      table.insert(out, blk)
    end
    table.insert(out, pandoc.RawBlock("latex", "\\end{landscape}"))
    return out
  end

  if el.identifier and el.identifier:match("^lst%-") then
    local cap_parts = {}
    local code_block = nil
    for _, blk in ipairs(el.content) do
      if blk.t == "CodeBlock" and not code_block then
        code_block = blk
      elseif blk.t == "Para" or blk.t == "Plain" then
        table.insert(cap_parts, inlines_to_latex(blk.content))
      end
    end
    if code_block then
      local cap = table.concat(cap_parts, " ")
      if cap == "" and code_block.attributes["caption"] then
        cap = latex_escape(code_block.attributes["caption"])
      end
      local lang = code_block.classes[1] or ""
      local opts = { "label={" .. el.identifier .. "}" }
      if cap ~= "" then table.insert(opts, "caption={" .. cap .. "}") end
      if lang ~= "" then
        local lang_map = {
          py = "Python", python = "Python", sh = "bash", bash = "bash",
          r = "R", tex = "TeX", sql = "SQL", c = "C", cpp = "C++",
          java = "Java", json = "", yaml = "", dot = "",
        }
        local mapped = lang_map[lang:lower()]
        if mapped and mapped ~= "" then table.insert(opts, "language=" .. mapped) end
      end
      local raw = "\\begin{lstlisting}[" .. table.concat(opts, ",") .. "]\n"
        .. code_block.text .. "\n\\end{lstlisting}"
      return pandoc.RawBlock("latex", raw)
    end
  end
  return nil
end

function CodeBlock(el)
  local has_lst = (el.identifier and el.identifier:match("^lst%-")) or el.attributes["caption"]
  if not has_lst then
    return nil
  end
  local opts = {}
  if el.identifier and el.identifier ~= "" then
    table.insert(opts, "label={" .. el.identifier .. "}")
  end
  if el.attributes["caption"] and el.attributes["caption"] ~= "" then
    table.insert(opts, "caption={" .. latex_escape(el.attributes["caption"]) .. "}")
  end
  local lang = el.classes[1] or ""
  local lang_map = {
    py = "Python", python = "Python", sh = "bash", bash = "bash",
    r = "R", tex = "TeX", sql = "SQL", c = "C", cpp = "C++", java = "Java",
  }
  local mapped = lang_map[lang:lower()]
  if mapped and mapped ~= "" then
    table.insert(opts, "language=" .. mapped)
  end
  local opt_str = #opts > 0 and ("[" .. table.concat(opts, ",") .. "]") or ""
  local raw = "\\begin{lstlisting}" .. opt_str .. "\n" .. el.text .. "\n\\end{lstlisting}"
  return pandoc.RawBlock("latex", raw)
end

function Table(tbl)
  local ncols = #tbl.colspecs
  if ncols == 0 then return nil end
  local cols = {}
  for _, spec in ipairs(tbl.colspecs) do
    table.insert(cols, align_char(spec[1]))
  end
  local col_fmt = table.concat(cols, "")

  local lines = {
    "\\begin{table}[htbp]",
    "\\centering",
    "\\begin{adjustbox}{max width=\\linewidth}",
    "\\begin{tabular}{" .. col_fmt .. "}",
    "\\toprule",
  }
  if tbl.head and tbl.head.rows and #tbl.head.rows > 0 then
    for _, row in ipairs(tbl.head.rows) do
      local cells = {}
      for _, cell in ipairs(row.cells) do
        table.insert(cells, "\\textbf{" .. cell_to_latex(cell) .. "}")
      end
      table.insert(lines, table.concat(cells, " & ") .. " \\\\")
    end
    table.insert(lines, "\\midrule")
  end
  for _, body in ipairs(tbl.bodies) do
    for _, row in ipairs(body.body) do
      local cells = {}
      for _, cell in ipairs(row.cells) do
        table.insert(cells, cell_to_latex(cell))
      end
      table.insert(lines, table.concat(cells, " & ") .. " \\\\")
    end
  end
  table.insert(lines, "\\bottomrule")
  table.insert(lines, "\\end{tabular}")
  table.insert(lines, "\\end{adjustbox}")

  local cap_text = ""
  if tbl.caption and tbl.caption.long and #tbl.caption.long > 0 then
    local doc = pandoc.Pandoc(tbl.caption.long)
    cap_text = pandoc.write(doc, "latex", pandoc.WriterOptions({ cite_method = "biblatex" }))
    cap_text = cap_text:gsub("%s+$", ""):gsub("\n+", " ")
  end
  -- Extract trailing {#tbl-...} if written inline in markdown table caption.
  local label = (tbl.identifier and tbl.identifier ~= "") and tbl.identifier or nil
  local inline_lbl = cap_text:match("%s*\\{#(tbl%-[%w%-_]+)\\}%s*$")
  if inline_lbl then
    label = label or inline_lbl
    cap_text = cap_text:gsub("%s*\\{#tbl%-[%w%-_]+\\}%s*$", "")
  end
  if cap_text ~= "" then
    table.insert(lines, "\\caption{" .. cap_text .. "}")
  end
  if label then
    table.insert(lines, "\\label{" .. label .. "}")
  end
  table.insert(lines, "\\end{table}")
  return pandoc.RawBlock("latex", table.concat(lines, "\n"))
end

function Para(el)
  -- Convert Quarto numbered display equation: `$$ ... $$ {#eq-name}`
  if #el.content >= 2 and el.content[1].t == "Math" and el.content[1].mathtype == "DisplayMath" then
    local tail = pandoc.utils.stringify(pandoc.List(el.content):filter(function(_, i) return i > 1 end))
    local eq_id = tail:match("^%s*{#(eq%-[%w%-_]+)}%s*$")
    if eq_id then
      local raw = "\\begin{equation}\n" .. el.content[1].text .. "\n\\label{" .. eq_id .. "}\n\\end{equation}"
      return pandoc.RawBlock("latex", raw)
    end
  end
  return nil
end

local function xref_inline(cid)
  if cid:match("^fig%-") then
    return pandoc.RawInline("latex", "Figure~\\ref{" .. cid .. "}")
  elseif cid:match("^tbl%-") then
    return pandoc.RawInline("latex", "Table~\\ref{" .. cid .. "}")
  elseif cid:match("^eq%-") then
    return pandoc.RawInline("latex", "Equation~\\eqref{" .. cid .. "}")
  elseif cid:match("^lst%-") then
    return pandoc.RawInline("latex", "Listing~\\ref{" .. cid .. "}")
  end
  return nil
end

function Cite(el)
  if #el.citations == 0 then return nil end
  local first_xref = xref_inline(el.citations[1].id)
  if not first_xref then return nil end
  if #el.citations == 1 then
    return first_xref
  end
  -- Pandoc merges `@eq-foo [@bar; @baz]` into one Cite element; split cleanly.
  local rest = {}
  for i = 2, #el.citations do
    local c = el.citations[i]
    c.mode = pandoc.NormalCitation
    table.insert(rest, c)
  end
  return { first_xref, pandoc.Space(), pandoc.Cite({}, rest) }
end
"""

#: Workspace helper script (`pipeline/build.py`): renders Graphviz diagrams, syncs `bib/*.bib`,
#: and builds `review.pdf` via Quarto (when installed) or Pandoc + LuaLaTeX + Biber.
BUILD_SCRIPT_PY = r'''#!/usr/bin/env python3
"""Workspace build helper for the arXiv working-paper `text` benchmark.

Subcommands:
    python3 pipeline/build.py diagrams             # compile figures/*.dot -> .pdf + .png + layout checks
    python3 pipeline/build.py sync-bib             # merge & deduplicate bib/*.bib -> references.bib
    python3 pipeline/build.py pdf [main.qmd] [out] # compile main.qmd -> review.pdf (Quarto or Pandoc+Biber)
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GRAPHVIZ_CLI_DEFAULTS: list[str] = [
    "-Gfontname=Helvetica",
    "-Gfontsize=10",
    "-Gfontcolor=#1E293B",
    "-Gbgcolor=white",
    "-Gpad=0.25",
    "-Gnodesep=0.55",
    "-Granksep=0.65",
    "-Gsplines=true",
    "-Goverlap=false",
    "-Nshape=box",
    "-Nstyle=rounded,filled",
    "-Nfontname=Helvetica",
    "-Nfontsize=10",
    "-Nfontcolor=#0F172A",
    "-Nfillcolor=#F4F7FA",
    "-Ncolor=#1A3E6F",
    "-Npenwidth=1.2",
    "-Nmargin=0.20,0.12",
    "-Efontname=Helvetica",
    "-Efontsize=9",
    "-Efontcolor=#334155",
    "-Ecolor=#475569",
    "-Epenwidth=1.1",
    "-Earrowsize=0.75",
]

_INCLUDE_RE = re.compile(r"^\{\{<\s*include\s+([^\s>]+)\s*>\}\}$")
_BIB_ENTRY_RE = re.compile(r"(?m)^@\w+\s*\{\s*([^,\s]+)\s*,")
_PAGE_SIZE_RE = re.compile(r"Page size:\s*([0-9.]+)\s*x\s*([0-9.]+)\s*pts")


def _pdf_dimensions(pdf: Path) -> tuple[float, float] | None:
    if shutil.which("pdfinfo") is None or not pdf.is_file():
        return None
    proc = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    m = _PAGE_SIZE_RE.search(proc.stdout)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def cmd_diagrams(files: list[str]) -> int:
    if shutil.which("dot") is None:
        print("error: graphviz `dot` not found on PATH", file=sys.stderr)
        return 1
    fig_dir = ROOT / "figures"
    targets = [Path(f) for f in files] if files else sorted(fig_dir.glob("*.dot")) if fig_dir.is_dir() else []
    if not targets:
        print("diagrams: no .dot files found under figures/")
        return 0
    rc = 0
    for dot_path in targets:
        dot_path = dot_path if dot_path.is_absolute() else (ROOT / dot_path)
        if not dot_path.is_file():
            print(f"error: missing diagram source: {dot_path}", file=sys.stderr)
            rc = 1
            continue
        pdf_out = dot_path.with_suffix(".pdf")
        png_stem = dot_path.with_suffix("")
        png_out = dot_path.with_suffix(".png")
        proc = subprocess.run(
            ["dot", "-Tpdf", *GRAPHVIZ_CLI_DEFAULTS, str(dot_path), "-o", str(pdf_out)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(f"FAILED {dot_path.name}: {proc.stderr.strip()}", file=sys.stderr)
            rc = 1
            continue
        # Rasterize the exact PDF output to PNG for visual inspection.
        if shutil.which("pdftoppm") is not None:
            rproc = subprocess.run(
                ["pdftoppm", "-png", "-r", "150", "-singlefile", str(pdf_out), str(png_stem)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            if rproc.returncode != 0:
                print(f"warning: pdftoppm failed for {pdf_out.name}: {rproc.stderr.strip()}", file=sys.stderr)
        else:
            subprocess.run(
                ["dot", "-Tpng", "-Gdpi=150", *GRAPHVIZ_CLI_DEFAULTS, str(dot_path), "-o", str(png_out)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
        dims = _pdf_dimensions(pdf_out)
        if dims:
            w, h = dims
            ratio = w / h if h > 0 else 0.0
            warn = ""
            if ratio > 3.5 or (0 < ratio < 0.3):
                warn = " [WARN: extreme aspect ratio — consider rankdir/clustering/label wrapping]"
            print(
                f"OK {dot_path.name} -> {pdf_out.name}, {png_out.name} "
                f"({w:.0f}x{h:.0f} pt, aspect={ratio:.2f}){warn}"
            )
        else:
            print(f"OK {dot_path.name} -> {pdf_out.name}, {png_out.name}")
    return rc


def _split_bib_entries(text: str) -> list[tuple[str, str]]:
    """Split a .bib file into `(cite_key, raw_entry)` pairs preserving full braces & annote."""
    entries: list[tuple[str, str]] = []
    i = 0
    n = len(text)
    while i < n:
        at = text.find("@", i)
        if at == -1:
            break
        m = _BIB_ENTRY_RE.match(text, at)
        if not m:
            i = at + 1
            continue
        key = m.group(1)
        brace_start = text.find("{", at)
        depth = 0
        j = brace_start
        while j < n:
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    j += 1
                    break
            j += 1
        entries.append((key, text[at:j].strip()))
        i = j
    return entries


def cmd_sync_bib() -> int:
    bib_dir = ROOT / "bib"
    target = ROOT / "references.bib"
    seen: dict[str, str] = {}
    sources: list[Path] = []
    if target.is_file():
        sources.append(target)
    if bib_dir.is_dir():
        sources.extend(sorted(bib_dir.glob("*.bib")))
    for src in sources:
        for key, raw in _split_bib_entries(src.read_text(encoding="utf-8", errors="replace")):
            seen[key] = raw
    header = (
        "% Consolidated UTF-8 BibLaTeX bibliography (synced by pipeline/build.py sync-bib)\n"
        "% Each entry should carry `annote = {...}` summarizing the source's main findings.\n\n"
    )
    body = "\n\n".join(seen.values())
    target.write_text(header + (body + "\n" if body else ""), encoding="utf-8")
    print(f"sync-bib: wrote {len(seen)} unique BibTeX entr(y/ies) to {target.name}")
    return 0


def _expand_includes(qmd_path: Path, seen: set[Path] | None = None) -> str:
    seen = set(seen or set())
    resolved = qmd_path.resolve()
    if resolved in seen:
        raise RuntimeError(f"cyclic include detected: {qmd_path}")
    seen.add(resolved)
    out: list[str] = []
    for line in qmd_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _INCLUDE_RE.match(line.strip())
        if m:
            inc = (qmd_path.parent / m.group(1)).resolve()
            if not inc.is_file():
                raise FileNotFoundError(f"included file not found: {m.group(1)}")
            out.append(_expand_includes(inc, seen))
            out.append("")
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def _build_with_quarto(src: Path, out_pdf: Path) -> int:
    cmd = ["quarto", "render", str(src), "--to", "pdf", "--output", out_pdf.name]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(proc.stdout[-1200:], file=sys.stderr)
        print(proc.stderr[-1200:], file=sys.stderr)
        return proc.returncode
    return 0


def _build_with_pandoc_biber(src: Path, out_pdf: Path) -> int:
    build_dir = ROOT / "pipeline" / ".build"
    build_dir.mkdir(parents=True, exist_ok=True)
    expanded = build_dir / "expanded.md"
    expanded.write_text(_expand_includes(src), encoding="utf-8")

    stem = out_pdf.stem
    tex_path = build_dir / f"{stem}.tex"
    pandoc_cmd = [
        "pandoc",
        str(expanded),
        "--from",
        "markdown+tex_math_dollars+raw_tex+fenced_divs+implicit_figures+citations",
        "--standalone",
        "--biblatex",
        "--number-sections",
        "--template",
        str(ROOT / "pipeline" / "arxiv.tex"),
        "--lua-filter",
        str(ROOT / "pipeline" / "arxiv-filters.lua"),
        "-o",
        str(tex_path),
    ]
    p_proc = subprocess.run(pandoc_cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    if p_proc.returncode != 0:
        print(f"pandoc failed (rc={p_proc.returncode}):\n{p_proc.stderr[-1500:]}", file=sys.stderr)
        return p_proc.returncode

    def _lualatex() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "lualatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={build_dir}",
                str(tex_path),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    for pass_no in (1,):
        lp = _lualatex()
        if lp.returncode != 0:
            err_tail = f"{lp.stdout[-1500:]}\n{lp.stderr[-500:]}"
            print(f"lualatex pass {pass_no} failed:\n{err_tail}", file=sys.stderr)
            return lp.returncode

    bcf = build_dir / f"{stem}.bcf"
    if bcf.is_file():
        bp = subprocess.run(
            ["biber", "--input-directory", str(ROOT), str(build_dir / stem)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if bp.returncode != 0:
            b_tail = f"{bp.stdout[-1200:]}\n{bp.stderr[-1200:]}"
            print(f"biber failed (rc={bp.returncode}):\n{b_tail}", file=sys.stderr)
            return bp.returncode
        for line in (bp.stdout + "\n" + bp.stderr).splitlines():
            if "WARN" in line or "ERROR" in line:
                print(f"  [biber] {line}")

    for pass_no in (2, 3):
        lp = _lualatex()
        if lp.returncode != 0:
            err_tail = f"{lp.stdout[-1500:]}\n{lp.stderr[-500:]}"
            print(f"lualatex pass {pass_no} failed:\n{err_tail}", file=sys.stderr)
            return lp.returncode

    built_pdf = build_dir / f"{stem}.pdf"
    if not built_pdf.is_file():
        print("error: lualatex finished without producing PDF", file=sys.stderr)
        return 1
    shutil.copy2(built_pdf, out_pdf)

    log_file = build_dir / f"{stem}.log"
    if log_file.is_file():
        log_text = log_file.read_text(encoding="utf-8", errors="replace")
        undef = [ln for ln in log_text.splitlines() if "Citation `" in ln or "undefined" in ln.lower()]
        for ln in undef[:10]:
            print(f"  [latex-warn] {ln.strip()}")
    return 0


def cmd_pdf(input_file: str, output_file: str) -> int:
    # Render any .dot figures first if figures/ has .dot sources.
    if (ROOT / "figures").is_dir() and list((ROOT / "figures").glob("*.dot")):
        if cmd_diagrams([]) != 0:
            return 1
    if (ROOT / "bib").is_dir() and list((ROOT / "bib").glob("*.bib")):
        cmd_sync_bib()

    src = ROOT / input_file
    out_pdf = ROOT / output_file
    if not src.is_file():
        print(f"error: source file not found: {src}", file=sys.stderr)
        return 1

    engine = "quarto" if shutil.which("quarto") is not None else "pandoc+lualatex+biber"
    rc = _build_with_quarto(src, out_pdf) if engine == "quarto" else _build_with_pandoc_biber(src, out_pdf)
    if rc != 0:
        return rc
    if not out_pdf.is_file() or out_pdf.stat().st_size == 0:
        print("error: build produced empty or missing PDF", file=sys.stderr)
        return 1

    pages = "?"
    if shutil.which("pdfinfo") is not None:
        ip = subprocess.run(["pdfinfo", str(out_pdf)], capture_output=True, text=True, check=False)
        m = re.search(r"Pages:\s*(\d+)", ip.stdout)
        if m:
            pages = m.group(1)
    print(f"OK ({engine}): {out_pdf.name} ({out_pdf.stat().st_size} bytes, {pages} page(s))")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="arXiv working-paper build helper")
    sub = p.add_subparsers(dest="cmd", required=True)
    p_d = sub.add_parser("diagrams", help="Compile figures/*.dot -> .pdf + .png with styled defaults")
    p_d.add_argument("files", nargs="*", help="Optional specific .dot files")
    sub.add_parser("sync-bib", help="Merge bib/*.bib into references.bib")
    p_pdf = sub.add_parser("pdf", help="Compile main.qmd -> review.pdf")
    p_pdf.add_argument("--input", default="main.qmd")
    p_pdf.add_argument("--output", default="review.pdf")
    args = p.parse_args(argv)
    if args.cmd == "diagrams":
        return cmd_diagrams(args.files)
    if args.cmd == "sync-bib":
        return cmd_sync_bib()
    return cmd_pdf(args.input, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
'''

#: Starter `references.bib` seeded into every `text` workspace.
STARTER_REFERENCES_BIB = """\
% Shared UTF-8 BibLaTeX bibliography (`biblatex` + `biber`).
% Research subagents write per-task fragments to `bib/<task-id>.bib`;
% run `python3 pipeline/build.py sync-bib` to consolidate into `references.bib`.
% Every entry MUST include an `annote = {...}` field summarizing the source's
% main findings so downstream chapter writers and reviewers can cite accurately.
"""


def starter_main_qmd(paper_name: str, *, date_str: str | None = None) -> str:
    today = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"""\
---
title: "Critical Reassessment of {paper_name}"
short-title: "Critical Reassessment"
author: "{DEFAULT_AUTHOR}"
affiliation: "{DEFAULT_AFFILIATION}"
date: "{today}"
arxiv-category: "TBD (set appropriate arXiv category, e.g. econ.GN)"
bibliography: references.bib
abstract: >
  Replace with a concise standalone abstract summarizing the reviewed paper,
  the scope of this reassessment, key empirical and theoretical findings, and
  main conclusions.
keywords:
  - literature review
  - reassessment
format:
  pdf:
    documentclass: article
    pdf-engine: lualatex
    cite-method: biblatex
    biblio-engine: biber
    template: pipeline/arxiv.tex
    fig-cap-location: bottom
    tbl-cap-location: bottom
    number-sections: true
---

<!-- Stitch approved chapters via Quarto includes (one per section): -->
<!-- {{{{< include chapters/01-introduction.qmd >}}}} -->
"""


def preflight() -> list[str]:
    """Return human-readable descriptions of missing required pipeline tools ([] = OK)."""
    missing: list[str] = []
    for tool, hint in (
        ("lualatex", "pacman -S texlive-core"),
        ("biber", "pacman -S biber"),
        ("dot", "pacman -S graphviz"),
        ("pdftoppm", "pacman -S poppler"),
    ):
        if shutil.which(tool) is None:
            missing.append(f"{tool} not on PATH ({hint})")
    if shutil.which("quarto") is None and shutil.which("pandoc") is None:
        missing.append("neither quarto nor pandoc on PATH (install quarto or `pacman -S pandoc`)")
    if shutil.which("kpsewhich") is not None:
        for sty, hint in (
            ("biblatex.sty", "pacman -S texlive-bibtexextra"),
            ("adjustbox.sty", "pacman -S texlive-latexextra"),
            ("pdflscape.sty", "pacman -S texlive-latexrecommended"),
            ("listings.sty", "pacman -S texlive-latexrecommended"),
        ):
            proc = subprocess.run(
                ["kpsewhich", sty],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                missing.append(f"LaTeX package {sty} not found ({hint})")
    else:
        missing.append("kpsewhich not on PATH (pacman -S texlive-core)")
    return missing


def write_starter_files(ws: Path, *, paper_name: str = "paper.pdf", date_str: str | None = None) -> Path:
    """Seed `pipeline/`, `figures/`, `bib/`, `references.bib`, and `main.qmd` in `ws`."""
    pipeline = ws / "pipeline"
    pipeline.mkdir(parents=True, exist_ok=True)
    (ws / "figures").mkdir(exist_ok=True)
    (ws / "bib").mkdir(exist_ok=True)

    arxiv_tex = pipeline / "arxiv.tex"
    arxiv_tex.write_text(ARXIV_TEMPLATE_TEX, encoding="utf-8")
    (pipeline / "arxiv-filters.lua").write_text(ARXIV_LUA_FILTER, encoding="utf-8")
    (pipeline / "graphviz-defaults.dot").write_text(GRAPHVIZ_DEFAULTS_DOT, encoding="utf-8")
    build_py = pipeline / "build.py"
    build_py.write_text(BUILD_SCRIPT_PY, encoding="utf-8")
    build_py.chmod(0o755)

    ref_bib = ws / "references.bib"
    if not ref_bib.exists():
        ref_bib.write_text(STARTER_REFERENCES_BIB, encoding="utf-8")
    main_qmd = ws / "main.qmd"
    if not main_qmd.exists():
        main_qmd.write_text(starter_main_qmd(paper_name, date_str=date_str), encoding="utf-8")
    return arxiv_tex


def selftest(ws: Path) -> tuple[bool, str]:
    """Run an end-to-end arXiv working-paper build (Graphviz + biblatex/biber + LuaLaTeX)."""
    missing = preflight()
    if missing:
        return False, "pipeline preflight failed: " + "; ".join(missing)

    write_starter_files(ws, paper_name="selftest-paper.pdf", date_str="2026-12-14")
    (ws / "chapters").mkdir(exist_ok=True)
    (ws / "bib" / "t1.bib").write_text(
        """\
@article{stiglitz2011,
  author  = {Joseph E. Stiglitz},
  title   = {Rethinking Macroeconomics: What Failed, and How to Repair It},
  journal = {Journal of the European Economic Association},
  year    = {2011},
  volume  = {9},
  number  = {4},
  pages   = {591--645},
  doi     = {10.1111/j.1542-4774.2011.01030.x},
  annote  = {Critiques pre-2008 DSGE models and calls for credit, information, and non-convexity.}
}
""",
        encoding="utf-8",
    )
    (ws / "figures" / "flow.dot").write_text(
        """\
digraph G {
  rankdir=LR;
  A [label="Literature\\nResearch"];
  B [label="references.bib\\n(with annote)"];
  C [label="arXiv PDF\\n(Quarto/LuaLaTeX)"];
  A -> B -> C;
}
""",
        encoding="utf-8",
    )
    (ws / "chapters" / "01-intro.qmd").write_text(
        """\
# Introduction

Recent macroeconomic reassessments build on @stiglitz2011 and cite key critiques [@stiglitz2011].
See @fig-flow, @tbl-summary, @eq-euler, and @lst-check.

![Benchmark compilation workflow.](figures/flow.pdf){#fig-flow width=85%}

| Aspect | Baseline | Reassessment |
|---|---|---|
| Bibliography | Plain text | BibLaTeX + Biber |
| Diagrams | None | Graphviz vector PDF |

: Comparison of benchmark pipeline capabilities. {#tbl-summary}

$$
C_t^{-\\sigma} = \\beta \\mathbb{E}_t \\left[ C_{t+1}^{-\\sigma} (1 + r_{t+1}) \\right]
$$ {#eq-euler}

```python {#lst-check caption="Minimal pipeline verification snippet."}
def verify_pdf(header: bytes) -> bool:
    return header.startswith(b"%PDF-")
```
""",
        encoding="utf-8",
    )
    (ws / "main.qmd").write_text(
        """\
---
title: "Self-Test Working Paper: arXiv Pipeline Verification"
short-title: "arXiv Pipeline Self-Test"
author: "Donald DUCK"
affiliation: "McDuck University, Duckburg"
date: "2026-12-14"
arxiv-category: "econ.GN"
bibliography: references.bib
abstract: >
  Verifies the arXiv LaTeX template, BibLaTeX/Biber UTF-8 citations, Graphviz
  vector diagram compilation, numbered equations, captioned tables below, and
  numbered code listings.
keywords:
  - arXiv template
  - biblatex
  - graphviz
format:
  pdf:
    documentclass: article
    pdf-engine: lualatex
    cite-method: biblatex
    biblio-engine: biber
    template: pipeline/arxiv.tex
    fig-cap-location: bottom
    tbl-cap-location: bottom
    number-sections: true
---

{{< include chapters/01-intro.qmd >}}
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, str(ws / "pipeline" / "build.py"), "pdf", "--output", "selftest.pdf"],
        cwd=str(ws),
        capture_output=True,
        text=True,
        check=False,
    )
    out_pdf = ws / "selftest.pdf"
    if proc.returncode != 0:
        return False, f"arXiv build failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
    if not out_pdf.is_file() or out_pdf.stat().st_size == 0:
        return False, "build reported success but produced no PDF"
    if not (ws / "figures" / "flow.png").is_file():
        return False, "diagram PNG rasterization missing (figures/flow.png)"
    return True, proc.stdout.strip().splitlines()[-1]
