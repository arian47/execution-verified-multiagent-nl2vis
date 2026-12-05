#!/usr/bin/env python3
"""Pilot-diagnosis method on every paired legality failure. No API calls.

Run with the VisEval venv. Writes archive/analysis/paired_diagnosis/.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "evaluation/analysis"))
sys.path.insert(0, str(REPO / "evaluation/runners"))
sys.path.insert(0, str(REPO / "evaluation/tools"))

os.environ.setdefault("MPLBACKEND", "Agg")

from batch import load_records  # noqa: E402
from diagnose_pilot import latest_doc, one_system, strip_decor  # noqa: E402
from pilot_common import viseval150_spec  # noqa: E402

RECORDS = REPO / "results/viseval150"
WORK = REPO / "archive/runs/viseval150_work"
OUT = REPO / "results/analysis/paired_diagnosis"
PI_ROOT = WORK / "pi/codestral-latest"


def _mpl(library: str | None) -> bool:
    low = (library or "").lower()
    return "matplotlib" in low or "seaborn" in low


def _code(system: str, item: str) -> str:
    if system == "pi":
        path = PI_ROOT / "work" / item / "work" / "chart.py"
        return path.read_text(encoding="utf-8") if path.is_file() else ""
    _stamp, doc = latest_doc(item)
    return str((doc.get("final") or {}).get("response_text") or "")


def _class(library: str | None, row: dict) -> str:
    if row.get("legality_flipped"):
        return "d"
    if row.get("strip_error"):
        return "syntax"
    if not _mpl(library):
        return "a"
    if row.get("validity") is False:
        return "invalid"
    failed = [
        check["aspect"] for check in row["checks"]
        if not check["answer"] and check["aspect"] not in ("code execution", "surface-form check")
    ]
    return "check:" + ",".join(failed)


def main() -> None:
    rows = []
    for system, folder in (("framework", RECORDS / "framework"), ("pi", RECORDS / "pi")):
        for record in load_records(folder):
            vis = record.get("vis_eval") or {}
            if vis.get("legality") is not False and vis.get("validity") is not False:
                continue
            spec = viseval150_spec(record["item_id"])
            table = Path(spec["tables"][0])
            code = _code(system, record["item_id"])
            folder_out = OUT / record["item_id"].replace("/", "_")
            scored = one_system(code, spec, table, folder_out, system, True)
            scored.pop("code", None)
            scored["class"] = _class(record.get("library"), scored)
            rows.append({
                "item": record["item_id"],
                "system": system,
                "library": record.get("library"),
                "record_validity": vis.get("validity"),
                "record_legality": vis.get("legality"),
                "diagnosis": scored,
            })
            print(record["item_id"], system, scored["class"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "facts.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        if row["record_legality"] is not False and row["diagnosis"]["class"] != "a":
            continue
        key = (row["system"], row["diagnosis"]["class"])
        counts[key] = counts.get(key, 0) + 1
    lines = [
        "# paired legality diagnosis",
        "",
        "Same decoration-removal test as the pilot diagnosis. Class d is a legality flip after",
        "titles, value labels, annotations, grid, and colour styling are removed. Class a is a",
        "non-matplotlib output or a chart that fails validity. Other rows keep the VisEval check",
        "that still fails. Those are not forced into the pilot's hand labels e, f, or g.",
        "",
        "| System | Class | Count |",
        "| --- | --- | --- |",
    ]
    for (system, clazz), count in sorted(counts.items()):
        lines.append(f"| {system} | {clazz} | {count} |")
    lines.append("")
    lines.append(f"Charts diagnosed: {len(rows)}.")
    lines.append("")
    (OUT / "classes.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT / "classes.md")


if __name__ == "__main__":
    main()
