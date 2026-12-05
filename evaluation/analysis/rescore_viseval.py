#!/usr/bin/env python3
"""Rescore stored VisEval code with VisEval caches removed. No API calls."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "evaluation/runners"))
sys.path.insert(0, str(REPO / "evaluation/tools"))

from pilot_common import viseval150_spec, score_vis  # noqa: E402
from viseval_framework import _code  # noqa: E402

RECORDS = REPO / "results/viseval150"
WORK = REPO / "archive/runs/viseval150_work"
OUT = REPO / "results/analysis"
LABELS = ("changed request", "wrong aggregation", "wrong field", "order ignored", "styling artifact", "other")


def _records(system: str) -> list[dict]:
    folder = RECORDS / system
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))]


def _framework_code(item: str) -> str:
    runs = WORK / "framework/codestral-latest/delivery/pipeline_runs"
    found = []
    for path in runs.glob(f"viseval150-{item}-*/*.json"):
        stamp = int(path.parent.name.rsplit("-", 1)[-1])
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("status") == "complete":
            found.append((stamp, doc))
    if not found:
        return ""
    return _code(max(found)[1].get("final") or {})


def _pi_code(item: str) -> str:
    path = WORK / "pi/codestral-latest/work" / item / "work" / "chart.py"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _cached(system: str, item: str) -> dict | None:
    path = WORK / system / "codestral-latest/work" / item / "viseval" / item / "result.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _checks(payload: dict | None) -> list[str]:
    if not payload:
        return []
    rows = (payload.get("evaluations") or [[]])[0]
    return [f"{row.get('aspect')}: {row.get('rationale')}" for row in rows if row.get("answer") is False]


def _chart(system: str, item: str) -> str:
    folder = WORK / system / "codestral-latest/work" / item / "viseval" / item
    for name in ("0.svg", "0.png"):
        path = folder / name
        if path.is_file():
            return str(path.relative_to(REPO))
    return ""


def _delete_caches() -> int:
    removed = 0
    for system in ("framework", "pi"):
        root = WORK / system / "codestral-latest/work"
        for path in root.rglob("result.json"):
            path.unlink()
            removed += 1
    return removed


def main() -> None:
    stored_code = {}
    old_checks = {}
    records = {}
    for system, reader in (("framework", _framework_code), ("pi", _pi_code)):
        records[system] = {row["item_id"]: row for row in _records(system)}
        for item in records[system]:
            stored_code[(system, item)] = reader(item)
            old_checks[(system, item)] = _checks(_cached(system, item))
    removed = _delete_caches()
    print(f"deleted {removed} result.json", flush=True)
    diffs = []
    for system in ("framework", "pi"):
        for item, record in records[system].items():
            spec = viseval150_spec(item)
            logs = WORK / system / "codestral-latest/work" / item / "viseval"
            fresh = score_vis(stored_code[(system, item)], spec, logs)
            stored = record.get("vis_eval") or {}
            if any(stored.get(key) != fresh.get(key) for key in ("validity", "legality", "layout")):
                diffs.append({
                    "system": system,
                    "item": item,
                    "stored": {key: stored.get(key) for key in ("validity", "legality", "layout")},
                    "fresh": fresh,
                })
                print("DIFF", system, item, stored, fresh, flush=True)
            else:
                print("ok", system, item, flush=True)
    (OUT / "viseval_rescore.json").write_text(json.dumps({"deleted_caches": removed, "differences": diffs}, indent=2) + "\n", encoding="utf-8")
    _discordant(records, old_checks)
    print(f"differences {len(diffs)}", flush=True)


def _discordant(records: dict, old_checks: dict) -> None:
    framework = records["framework"]
    pi = records["pi"]
    rows = []
    for item in framework:
        if item not in pi:
            continue
        fw = (framework[item].get("vis_eval") or {}).get("legality") is True
        other = (pi[item].get("vis_eval") or {}).get("legality") is True
        if fw == other:
            continue
        spec = viseval150_spec(item)
        rows.append({
            "item_id": item,
            "query": spec["nl_queries"][0],
            "framework_failing_checks": " | ".join(old_checks.get(("framework", item), [])),
            "pi_failing_checks": " | ".join(old_checks.get(("pi", item), [])),
            "framework_chart": _chart("framework", item),
            "pi_chart": _chart("pi", item),
            "hand_label": "",
            "note": "",
        })
    path = OUT / "discordant_items.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"discordant {len(rows)} -> {path}", flush=True)
    print("hand_label values:", ", ".join(LABELS), flush=True)


if __name__ == "__main__":
    main()
