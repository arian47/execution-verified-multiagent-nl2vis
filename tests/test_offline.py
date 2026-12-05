#!/usr/bin/env python3
"""Offline checks for run-record schema, batch resume, quota stop, and routing.

Copied from evaluation/tools/test_batch_resume_and_routing.py with imports
adjusted for the public layout. No API keys required.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "evaluation" / "tools"
sys.path.insert(0, str(TOOLS))

from batch import QuotaStop, code_version, run_batch, write_record  # noqa: E402
from check_evaluation_routing import check  # noqa: E402
from run_record import validate  # noqa: E402


def sample(**over) -> dict:
    record = {
        "experiment": "viseval150",
        "system": "framework",
        "provider": "mistral",
        "model": "codestral-latest",
        "model_version": "codestral-2508",
        "plan": "free",
        "billed_cost": 0,
        "item_id": "1296",
        "goal_index": None,
        "git_head": "abc",
        "backend_diff_empty": True,
        "shippable": True,
        "vis_eval": None,
        "failure_cause": None,
        "reliability_round": 1,
        "attempts": 1,
        "regenerations": 0,
        "first_pass": True,
        "scaffold": False,
        "library": "matplotlib",
        "wall_seconds": 1.5,
        "rate_limit_wait_seconds": 0,
        "tokens": {
            "chart": {"input": 10, "output": 4, "cache_read": 0, "cache_write": 0},
            "run_summary": {"input": 1, "output": 1, "cache_read": 0, "cache_write": 0},
        },
        "list_price_cost": 0.25,
        "image_block": False,
        "flagged_shell": False,
        "thinking_wire": None,
        "stop_reason": "end_turn",
    }
    record.update(over)
    return record


def main() -> None:
    good = sample()
    good_errors = validate(good)
    bad = sample()
    del bad["model"]
    bad_errors = validate(bad)
    if good_errors:
        raise SystemExit(f"valid fixture failed: {good_errors}")
    if "missing model" not in bad_errors:
        raise SystemExit(f"invalid fixture did not fail: {bad_errors}")

    version = code_version()
    if not version["backend_diff_empty"]:
        raise SystemExit(f"backend diff is not empty: {version}")

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "viseval150" / "pi"
        folder.mkdir(parents=True)
        write_record(folder, sample(item_id="a", list_price_cost=1.0))
        write_record(folder, sample(item_id="b", list_price_cost=1.0))
        calls = []

        def resume(item_id):
            calls.append(item_id)
            return sample(item_id=item_id, list_price_cost=2.0)

        resumed = run_batch(folder, ["a", "b", "c"], resume)
        if calls != ["c"] or resumed["skipped"] != ["a", "b"] or resumed["ran"] != ["c"]:
            raise SystemExit(f"resume failed: calls={calls} {resumed}")
        if resumed["list_price_cost"] != 4.0:
            raise SystemExit(f"cost sum {resumed['list_price_cost']}")

        quota_dir = Path(tmp) / "quota"
        quota_dir.mkdir()

        def hit_quota(item_id):
            if item_id == "q":
                raise QuotaStop("rate limit")
            return sample(item_id=item_id, shippable=False, failure_cause="execution")

        stopped = run_batch(quota_dir, ["ok", "q", "later"], hit_quota)
        if stopped["stopped"] != "q" or stopped["ran"] != ["ok"]:
            raise SystemExit(f"quota stop failed: {stopped}")
        if (quota_dir / "q.json").exists() or (quota_dir / "later.json").exists():
            raise SystemExit("quota item wrote a record")
        if not (quota_dir / "ok.json").exists():
            raise SystemExit("chart failure was not recorded")

        zeros = {
            "chart": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
            "run_summary": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
        }
        capture_dir = Path(tmp) / "capture"
        capture_dir.mkdir()
        write_record(capture_dir, sample(item_id="kept", shippable=False, failure_cause="execution"))
        write_record(capture_dir, sample(item_id="empty", tokens=zeros, list_price_cost=0, shippable=True))
        write_record(
            capture_dir,
            sample(
                item_id="already",
                tokens=zeros,
                list_price_cost=0,
                shippable=False,
                failure_cause="execution",
                capture_redo="redone because the first attempt recorded no tokens",
            ),
        )
        capture_calls = []

        def recapture(item_id):
            capture_calls.append(item_id)
            if capture_calls.count(item_id) == 1 and item_id == "fresh":
                return sample(
                    item_id=item_id,
                    tokens=zeros,
                    list_price_cost=0,
                    shippable=False,
                    failure_cause="execution",
                )
            return sample(item_id=item_id, list_price_cost=3.0, shippable=False, failure_cause="execution")

        captured = run_batch(capture_dir, ["kept", "empty", "already", "fresh"], recapture)
        if capture_calls != ["empty", "fresh", "fresh"]:
            raise SystemExit(f"capture redo calls: {capture_calls}")
        empty = json.loads((capture_dir / "empty.json").read_text())
        fresh = json.loads((capture_dir / "fresh.json").read_text())
        if empty.get("capture_redo") != "redone because the first attempt recorded no tokens":
            raise SystemExit(f"empty redo not logged: {empty.get('capture_redo')}")
        if fresh.get("capture_redo") != "redone because the first attempt recorded no tokens":
            raise SystemExit(f"fresh redo not logged: {fresh.get('capture_redo')}")
        if empty["shippable"] is not False or fresh["list_price_cost"] != 3.0:
            raise SystemExit("redo did not keep the later outcome")
        if captured["skipped"] != ["kept", "already"]:
            raise SystemExit(f"capture skip failed: {captured['skipped']}")

    routing = check()
    out = REPO / "results/analysis/routing_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(routing, indent=2) + "\n", encoding="utf-8")
    if not routing["runner_side_ok"]:
        raise SystemExit(f"evaluation routing override failed: {json.dumps(routing)}")

    print(
        json.dumps(
            {
                "valid_fixture": "pass",
                "missing_model": bad_errors,
                "git_head": version["git_head"],
                "backend_diff_empty": version["backend_diff_empty"],
                "resume_calls": calls,
                "resume_skipped": resumed["skipped"],
                "quota_stopped": stopped["stopped"],
                "quota_ran": stopped["ran"],
                "cost": resumed["list_price_cost"],
                "routing_ok": routing["runner_side_ok"],
                "config_file_unchanged": routing["file_unchanged"],
                "routing_logic_model": routing["logic_model"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
