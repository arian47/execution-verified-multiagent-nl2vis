#!/usr/bin/env python3
"""Print the README main-results Markdown table from paper/numbers.tex.

No hand-typed values. No API calls.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from paths import repo_root  # noqa: E402

REPO = repo_root()


def macros(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    found = {}
    for match in re.finditer(r"\\newcommand\{\\([^}]+)\}\{([^}]*)\}", text):
        found[match.group(1)] = match.group(2)
    return found


def main() -> None:
    m = macros(REPO / "paper" / "numbers.tex")
    rows = [
        (
            "First-pass delivery (VisEval)",
            m["FirstPassFramework"],
            m["FirstPassPiVisEval"],
            "Table 5",
        ),
        (
            "Mean executions (VisEval)",
            m["ExecMeanFramework"],
            m["ExecMeanPiVisEval"],
            "Table 5",
        ),
        (
            "Legality (VisEval)",
            m["VisLegality"],
            m["VisPiLegality"],
            f"Table 4 (exact McNemar p = {m['McNemarP']})",
        ),
        (
            "Corpus non-shippable, Codestral (unpaired)",
            m["CorpusNSRCodestral"],
            m["CorpusNSRPiCodestral"],
            "Table 3",
        ),
        (
            "Corpus non-shippable, Claude 1 goal / 5 goals (framework only)",
            f"{m['CorpusNSRClaudeOne']} / {m['CorpusNSRClaudeFive']}",
            "n/a",
            "Table 3",
        ),
    ]
    print("| Quantity | Framework | Pi 1.3.0 | Paper |")
    print("|----------|-----------|---------|-------|")
    for quantity, framework, pi, paper in rows:
        print(f"| {quantity} | {framework} | {pi} | {paper} |")


if __name__ == "__main__":
    main()
