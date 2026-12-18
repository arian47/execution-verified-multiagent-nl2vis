#!/usr/bin/env python3
"""Build paper/main.tex and a latexpand-flattened single-file copy.

Writes:
  paper/build/main.pdf          normal latexmk build
  paper/build/main_flat.tex     single-file source for AAAI upload
  paper/build/main_flat.pdf     latexmk of the flattened source

Requires latexpand and latexmk on PATH. No API calls.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from paths import repo_root  # noqa: E402

REPO = repo_root()
PAPER = REPO / "paper"
BUILD = PAPER / "build"


def run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd)


def main() -> None:
    if not shutil.which("latexpand"):
        raise SystemExit("latexpand not found on PATH")
    if not shutil.which("latexmk"):
        raise SystemExit("latexmk not found on PATH")
    BUILD.mkdir(parents=True, exist_ok=True)
    # Normal build from paper/
    run(["latexmk", "-pdf", "-interaction=nonstopmode", "-outdir=build", "main.tex"], PAPER)
    # Flatten to a single .tex file, as the AAAI kit requires
    flat = BUILD / "main_flat.tex"
    run(["latexpand", "--keep-comments", "-o", str(flat), "main.tex"], PAPER)
    # Copy sidecars the flat file still needs (bib, sty, figures)
    for name in ("refs.bib", "aaai2027.sty", "aaai2027.bst", "item2065-framework.png", "item2065-pi.png"):
        src = PAPER / name
        if src.is_file():
            shutil.copy2(src, BUILD / name)
    run(["latexmk", "-pdf", "-interaction=nonstopmode", "main_flat.tex"], BUILD)
    print("wrote", BUILD / "main.pdf", "and", BUILD / "main_flat.pdf")


if __name__ == "__main__":
    main()
