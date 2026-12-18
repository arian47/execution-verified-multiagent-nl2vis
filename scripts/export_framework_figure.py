#!/usr/bin/env python3
"""Render Figure 1 (the TikZ framework figure in paper/main.tex) to docs/assets/framework.png.

Builds a standalone document from the figure's TikZ source with the paper's fonts
(T1, newtxtext, helvet, courier, as loaded by aaai2027.sty), then rasterizes it.
Requires pdflatex and pdftoppm (poppler). No API calls.

Command recorded for the release build:
  python scripts/export_framework_figure.py
  (pdflatex framework.tex, then pdftoppm -png -r 300 -singlefile framework.pdf docs/assets/framework)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from paths import repo_root  # noqa: E402

REPO = repo_root()
TEX = REPO / "paper" / "main.tex"
OUT = REPO / "docs" / "assets" / "framework.png"

HEADER = r"""\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{newtxtext}
\usepackage{helvet}
\usepackage{courier}
\usepackage{xcolor}
\usepackage{tikz}
"""


def figure_source(text: str) -> str:
    """Preamble block (libraries, colors, commands, styles) and the tikzpicture of fig:framework."""
    start = text.index("\\usetikzlibrary{arrows.meta,backgrounds,calc,shadows,shapes.geometric}")
    figure = text.index("\\begin{figure*}[t]", start)
    picture = text.index("\\begin{tikzpicture}", figure)
    end = text.index("\\end{tikzpicture}", picture) + len("\\end{tikzpicture}")
    if "\\label{fig:framework}" not in text[end : text.index("\\end{figure*}", end)]:
        raise SystemExit("tikzpicture found is not fig:framework")
    return HEADER + text[start:figure] + "\\begin{document}\n" + text[picture:end] + "\n\\end{document}\n"


def main() -> None:
    for tool in ("pdflatex", "pdftoppm"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} not on PATH")
    source = figure_source(TEX.read_text(encoding="utf-8"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "framework.tex").write_text(source, encoding="utf-8")
        subprocess.check_call(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "framework.tex"], cwd=tmp, stdout=subprocess.DEVNULL)
        subprocess.check_call(["pdftoppm", "-png", "-r", "300", "-singlefile", str(Path(tmp) / "framework.pdf"), str(OUT.with_suffix(""))])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
