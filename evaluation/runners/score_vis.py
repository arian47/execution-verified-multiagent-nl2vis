#!/usr/bin/env python3
"""Score one VisEval item. Layout check on, no judge. Run with the VisEval venv."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party/viseval"))
sys.path.insert(0, str(REPO / "evaluation/tools"))

from execute_vis import execute, raising_code  # noqa: E402
from viseval.evaluate import LEGAL_ASPECTS, VALID_ASPECTS, Evaluator  # noqa: E402


def webdriver() -> Path:
    root = REPO / "third_party/viseval_selenium_cache"
    hits = [path for path in root.rglob("chromedriver") if path.is_file()]
    if not hits:
        raise SystemExit(f"no chromedriver under {root}")
    return hits[0]


def main() -> None:
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    spec = payload["spec"]
    logs = Path(payload["logs"])

    class OneDataset:
        def __init__(self, item):
            self.dict = {item["id"]: item}
            self.benchmark = [item]

    class Fixed:
        def generate(self, nl_query, tables, config):
            return code or raising_code("generation failed: no code"), {"tables": tables}

        def execute(self, source, context, log_name=None):
            return execute(source, context, log_name)

    # VisEval returns a result.json already on disk and does not score again.
    cached = logs / spec["id"] / "result.json"
    if cached.is_file():
        cached.unlink()
    result = Evaluator(webdriver_path=str(webdriver())).evaluate(
        Fixed(),
        OneDataset(spec),
        {"library": "matplotlib", "logs": logs},
    )
    checks = result.details[0].results[0]

    def flag(aspects):
        rows = [row for row in checks if row.aspect in aspects]
        if not rows:
            return None
        return all(bool(row.answer) for row in rows)

    layout_rows = [row for row in checks if row.aspect == "layout check"]
    json.dump({
        "validity": flag(VALID_ASPECTS),
        "legality": flag(LEGAL_ASPECTS),
        "layout": bool(layout_rows[0].answer) if layout_rows else None,
    }, sys.stdout)


if __name__ == "__main__":
    main()
