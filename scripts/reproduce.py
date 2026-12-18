#!/usr/bin/env python3
"""Offline reproduction: regenerate numbers.tex, verify 324 macros, tests, PDF.

No model API calls. Use --skip-pdf when TeX Live is unavailable (CI does this).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from paths import repo_root  # noqa: E402

REPO = repo_root()
NUMBERS = REPO / "paper" / "numbers.tex"
EXPECTED_MACROS = 324


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=REPO)


def _macros(text: str) -> dict[str, str]:
    found = {}
    for match in re.finditer(r"\\newcommand\{\\([^}]+)\}\{([^}]*)\}", text):
        found[match.group(1)] = match.group(2)
    return found


def verify_numbers() -> None:
    before = NUMBERS.read_text(encoding="utf-8")
    run([sys.executable, "evaluation/analysis/paper_tables.py"])
    after = NUMBERS.read_text(encoding="utf-8")
    left = _macros(before)
    right = _macros(after)
    if len(left) != EXPECTED_MACROS or len(right) != EXPECTED_MACROS:
        raise SystemExit(f"expected {EXPECTED_MACROS} macros, got before={len(left)} after={len(right)}")
    if left != right:
        diffs = sorted(k for k in set(left) | set(right) if left.get(k) != right.get(k))
        raise SystemExit(f"numbers.tex mismatch on {len(diffs)} macros: {diffs[:20]}")
    print(f"numbers.tex: {len(left)}/{len(right)} macros match")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline reproduction of paper numbers and checks.")
    parser.add_argument(
        "--skip-pdf",
        action="store_true",
        help="Skip the LaTeX build (used in CI when TeX Live is not installed).",
    )
    args = parser.parse_args()

    verify_numbers()
    if args.skip_pdf:
        print("PDF build skipped (--skip-pdf)")
    else:
        if not shutil.which("latexmk") or not shutil.which("latexpand"):
            raise SystemExit("latexmk/latexpand not on PATH; install TeX Live or pass --skip-pdf")
        run([sys.executable, "scripts/build_paper.py"])
    run([sys.executable, "tests/test_offline.py"])
    run([sys.executable, "evaluation/runners/run_paired_batches.py", "--help"])
    run([sys.executable, "evaluation/baseline_pi/run_item.py", "--help"])
    run([sys.executable, "evaluation/runners/pi_corpus.py", "--help"])
    print("reproduce done")


if __name__ == "__main__":
    main()
