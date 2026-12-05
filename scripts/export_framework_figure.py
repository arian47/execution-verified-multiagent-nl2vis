#!/usr/bin/env python3
"""Export Figure 1 from the camera-ready PDF to docs/assets/framework.png.

Requires a built paper/build/main.pdf (run scripts/build_paper.py first)
and pdftoppm from poppler. No API calls.

Command recorded for the release build:
  pdftoppm -png -f N -l N -r 200 paper/build/main.pdf /tmp/framework-page
  (then crop the figure region to docs/assets/framework.png)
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
PDF = REPO / "paper" / "build" / "main.pdf"
OUT = REPO / "docs" / "assets" / "framework.png"


def main() -> None:
    if not PDF.is_file():
        raise SystemExit(f"missing {PDF}; run scripts/build_paper.py first")
    if not shutil.which("pdftoppm"):
        raise SystemExit("pdftoppm not on PATH (install poppler)")
    # Figure 1 is the tikz framework figure near the start of the Framework section.
    # Page index is taken from the camera-ready build (1-based for pdftoppm).
    page = 3
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "page"
        cmd = [
            "pdftoppm",
            "-png",
            "-f",
            str(page),
            "-l",
            str(page),
            "-r",
            "200",
            str(PDF),
            str(prefix),
        ]
        print("+", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)
        rendered = Path(f"{prefix}-3.png")
        if not rendered.is_file():
            # pdftoppm may emit -01 or -1 depending on version
            candidates = sorted(Path(tmp).glob("page*.png"))
            if not candidates:
                raise SystemExit("pdftoppm produced no PNG")
            rendered = candidates[0]
        # Crop to the figure band: keep the upper portion of the page where fig:framework sits.
        try:
            from PIL import Image
        except ImportError as exc:
            raise SystemExit("Pillow required to crop the figure") from exc
        image = Image.open(rendered)
        width, height = image.size
        # Heuristic crop for the floating figure* near the top of page 3.
        cropped = image.crop((0, int(height * 0.02), width, int(height * 0.42)))
        cropped.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
