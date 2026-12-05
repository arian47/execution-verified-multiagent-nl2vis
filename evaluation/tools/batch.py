#!/usr/bin/env python3
"""Resumable batch runner. One experiment, one system, one model.

A record is written only when the item finishes. A rerun skips items that
already have a record, except a record with no captured tokens: that item
is run once more and the redo is stored in capture_redo. Quota, credit,
and rate-limit errors stop the batch and leave that item without a record.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from run_record import validate

import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from paths import repo_root  # noqa: E402

REPO = repo_root()
# Compact released records live under results/{viseval150,corpus54}/...
RUNS = REPO / "results"


class QuotaStop(Exception):
    """Raised when the provider is out of quota, credit, or rate after SDK retries."""


def batch_dir(experiment: str, system: str, model: str | None = None, root: Path = RUNS) -> Path:
    """Record folder for one experiment/system. model is ignored; layout has no model segment."""
    path = root / experiment / system
    path.mkdir(parents=True, exist_ok=True)
    return path


def record_path(folder: Path, item_id: str) -> Path:
    safe = item_id.replace("/", "_")
    return folder / f"{safe}.json"


def code_version(repo: Path = REPO) -> dict:
    """Return HEAD and whether framework sources match the committed tree.

    Before the first commit (unborn HEAD), untracked framework files count as empty.
    """
    paths = [
        "backend/agent_framework/",
        "backend/agentic/",
        "backend/config.yaml",
    ]
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
    except subprocess.CalledProcessError:
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--", *paths], cwd=repo, text=True
        )
        dirty = any(
            line and not line.startswith("??") for line in status.splitlines()
        )
        return {"git_head": "unborn", "backend_diff_empty": not dirty}
    diff = subprocess.check_output(
        ["git", "diff", "HEAD", "--", *paths],
        cwd=repo,
        text=True,
    )
    return {"git_head": head, "backend_diff_empty": diff.strip() == ""}

def write_record(folder: Path, record: dict) -> Path:
    errors = validate(record)
    if errors:
        raise ValueError("; ".join(errors))
    path = record_path(folder, record["item_id"])
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def load_records(folder: Path) -> list[dict]:
    rows = []
    for path in sorted(folder.glob("*.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


def totals(records: list[dict]) -> dict:
    tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    for record in records:
        for side in ("chart", "run_summary"):
            block = record["tokens"][side]
            for key in tokens:
                tokens[key] += block[key]
    return {
        "items": len(records),
        "list_price_cost": sum(record["list_price_cost"] for record in records),
        "tokens": tokens,
    }


CAPTURE_REDO = "redone because the first attempt recorded no tokens"


def _token_total(record: dict) -> int:
    total = 0
    for side in ("chart", "run_summary"):
        for value in record["tokens"][side].values():
            total += int(value)
    return total


def _capture_miss(record: dict) -> bool:
    """Empty token capture, whatever the chart outcome was. One redo only."""
    return _token_total(record) == 0 and not record.get("capture_redo")


def run_batch(folder: Path, item_ids: list[str], run_one) -> dict:
    """run_one(item_id) returns a valid record, or raises QuotaStop.

    A finished record is skipped. A record with no captured tokens is run
    once more, and that redo is written into capture_redo. Chart failures
    that captured tokens stay as they are.
    """
    ran: list[str] = []
    skipped: list[str] = []
    stopped = None
    for item_id in item_ids:
        path = record_path(folder, item_id)
        replacing = False
        if path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not _capture_miss(existing):
                skipped.append(item_id)
                continue
            replacing = True
        try:
            record = run_one(item_id)
            if _capture_miss(record):
                record = run_one(item_id)
                record["capture_redo"] = CAPTURE_REDO
            elif replacing:
                record["capture_redo"] = CAPTURE_REDO
        except QuotaStop:
            stopped = item_id
            break
        if record["item_id"] != item_id:
            raise ValueError(f"record item_id {record['item_id']} != {item_id}")
        write_record(folder, record)
        ran.append(item_id)
    records = load_records(folder)
    return {"ran": ran, "skipped": skipped, "stopped": stopped, **totals(records)}
