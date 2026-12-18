#!/usr/bin/env python3
"""Delivery test. Re-render saved Pi chart.py files. No API calls."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PI_RUNS = REPO / "results/delivery/pi_runs"  # optional; not shipped in the public tree
BATCH = REPO / "results/delivery"
OUT = REPO / "evaluation/analysis/delivery_check.json"
ITEMS = ("claude_cars", "claude_airports", "claude_us-10m", "mistral_cars")
DATA_NAMES = {
    "claude_cars": "cars.json",
    "claude_airports": "airports.csv",
    "claude_us-10m": "us-10m.json",
    "mistral_cars": "cars.json",
}
EXPECT = {
    "claude_cars": {"plain": [112236], "close_noop": [112236]},
    "claude_airports": {"plain": [153428], "close_noop": [153428]},
    "claude_us-10m": {"plain": [216021], "close_noop": [216021]},
    "mistral_cars": {"plain": [], "close_noop": [24405]},
}
CLOSE_NOOP = """\
import matplotlib.pyplot as _plt_mod
def _plt_close_noop(*args, **kwargs):
    return None
_plt_mod.close = _plt_close_noop
"""


def _load_isolation():
    path = REPO / "evaluation/tools/framework_isolation.py"
    spec = importlib.util.spec_from_file_location("framework_isolation", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["framework_isolation"] = module
    spec.loader.exec_module(module)
    return module


def _png_sizes(result) -> list:
    sizes = []
    blobs = list(result.images or [])
    for artifact in result.artifacts or []:
        if isinstance(artifact, dict) and artifact.get("mime") == "image/png":
            url = artifact.get("data_url") or ""
            if url and url not in blobs:
                blobs.append(url)
    for url in blobs:
        if not isinstance(url, str) or "base64," not in url or not url.startswith("data:image/png"):
            continue
        raw = base64.b64decode(url.split("base64,", 1)[1])
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            sizes.append(len(raw))
    return sizes


def _one(label: str, code: str, data_path: Path, isolation) -> dict:
    folder = isolation.begin_item(label)
    target = folder / data_path.name
    target.write_bytes(data_path.read_bytes())
    from agent_framework.quality.execution_eval import evaluate_python_execution

    result = evaluate_python_execution(
        code,
        data_files=None,
        require_viz_artifact=True,
        visualization_task=True,
    )
    sizes = _png_sizes(result)
    return {
        "captured": bool(sizes),
        "png_bytes": sizes,
        "passed": bool(result.passed),
        "error": (result.message or result.stderr or "")[:500],
    }


def score_chart(code: str, data_path: Path, isolation, label: str) -> dict:
    """Re-render one chart through evaluate_python_execution. isolation.install already ran."""
    row = _one(label, CLOSE_NOOP + "\n" + code, data_path, isolation)
    row["shippable"] = bool(row["captured"] and row["passed"])
    return row


def main() -> None:
    os.environ["MPLBACKEND"] = "Agg"
    mpl_dir = BATCH / "mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    real_db = REPO / "backend/data/system/conversations.db"
    before = real_db.stat().st_mtime if real_db.is_file() else None
    isolation = _load_isolation()
    isolation.install(BATCH)
    rows = []
    mismatches = []
    for item in ITEMS:
        work = PI_RUNS / item / "work"
        code = (work / "chart.py").read_text(encoding="utf-8")
        data_path = work / DATA_NAMES[item]
        for mode, source in (("plain", code), ("close_noop", CLOSE_NOOP + "\n" + code)):
            row = _one(f"{item}-{mode}", source, data_path, isolation)
            row["item"] = item
            row["mode"] = mode
            row["expected_png_bytes"] = EXPECT[item][mode]
            rows.append(row)
            if row["png_bytes"] != EXPECT[item][mode]:
                mismatches.append(row)
            print(item, mode, row["png_bytes"], flush=True)
    after = real_db.stat().st_mtime if real_db.is_file() else None
    report = {"real_db_unchanged": before == after, "mismatches": len(mismatches), "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if mismatches or not report["real_db_unchanged"]:
        raise SystemExit(f"delivery mismatch: {json.dumps(report)}")
    print(json.dumps({"ok": True, "rows": len(rows), "real_db_unchanged": True}))


if __name__ == "__main__":
    if not PI_RUNS.is_dir():
        print("delivery self-check skipped: the recorded Pi runs are not in this tree")
        raise SystemExit(0)
    main()
