#!/usr/bin/env python3
"""Build results/analysis/pi_execution_summary.json from Pi events folders.

Source records for the paper numbers:
  archive/runs/viseval150_work/pi/codestral-latest/work/*/events.jsonl
  archive/runs/corpus54_work/pi/codestral-latest/work/*/events.jsonl

CLI takes the events root (the folder that contains per-item work dirs with
events.jsonl). Writes failed chart.py counts before the last execution per item.
No API calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "evaluation/baseline_pi"))
sys.path.insert(0, str(REPO / "evaluation/analysis"))

from run_item import chart_executions  # noqa: E402

OUT = REPO / "results/analysis/pi_execution_summary.json"


def _failed_output(exit_code, output: str) -> bool:
    low = (output or "").lower()
    return exit_code not in (0, None) or "traceback" in low or "error:" in low or "exception" in low


def _failed_before_last(flags: list[bool]) -> int:
    if len(flags) < 2:
        return 0
    return sum(1 for flag in flags[:-1] if flag)


def failed_before_for_events(path: Path) -> int:
    starts: dict[str, bool] = {}
    order: list[str] = []
    ends: dict[str, bool] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        event = json.loads(line)
        if event.get("toolName") != "bash":
            continue
        call_id = event.get("toolCallId")
        if event.get("type") == "tool_execution_start":
            command = (event.get("args") or {}).get("command") or ""
            if chart_executions(command):
                starts[call_id] = True
                order.append(call_id)
        elif event.get("type") == "tool_execution_end" and call_id in starts:
            result = event.get("result") or {}
            structured = result.get("structuredContent") or {}
            output = structured.get("output") or ""
            if not output:
                output = " ".join(
                    (part.get("text") or "")
                    for part in (result.get("content") or [])
                    if isinstance(part, dict)
                )
            ends[call_id] = _failed_output(structured.get("exit_code"), output)
    return _failed_before_last([ends.get(call_id, True) for call_id in order])


def summarize_events_root(events_root: Path) -> dict[str, int]:
    """events_root contains one subdir per item, each with events.jsonl."""
    out: dict[str, int] = {}
    for item_dir in sorted(events_root.iterdir()):
        if not item_dir.is_dir():
            continue
        path = item_dir / "events.jsonl"
        if not path.is_file():
            continue
        out[item_dir.name] = failed_before_for_events(path)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "events_roots",
        nargs="*",
        type=Path,
        help="One or more folders of per-item work dirs. Default: archived VisEval and corpus Pi work.",
    )
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    roots = args.events_roots or [
        REPO / "archive/runs/viseval150_work/pi/codestral-latest/work",
        REPO / "archive/runs/corpus54_work/pi/codestral-latest/work",
    ]
    labels = []
    batches: dict[str, dict[str, int]] = {}
    for root in roots:
        root = root.resolve()
        if "viseval150" in str(root):
            label = "viseval150"
        elif "corpus54" in str(root):
            label = "corpus54"
        else:
            label = root.name
        labels.append(label)
        batches[label] = summarize_events_root(root)
        print(label, len(batches[label]), "items from", root)
    payload = {
        "source": "Pi events.jsonl under the given work folders; failed chart.py runs before the last.",
        "events_roots": [str(p) for p in roots],
        "batches": batches,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
