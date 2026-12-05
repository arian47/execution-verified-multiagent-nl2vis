#!/usr/bin/env python3
"""Paired batches: corpus54 Pi and viseval150 framework and Pi.

Skips items that already have a record. A quota stop writes nothing for the
item in progress and exits. Run this file again to continue.

Use --only to run a single batch. No API calls happen until a batch starts.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pilot_common import (  # noqa: E402
    REPO,
    code_version,
    corpus_items,
    load_env,
    viseval150_items,
    apply_evaluation_routing,
)
from pace_proxy import serve  # noqa: E402
from pi_corpus import SYSTEM as PI, _agent_dir, run_pi_item  # noqa: E402
from viseval_framework import SYSTEM as FRAMEWORK, run_item as run_framework_item  # noqa: E402
from viseval_pi import run_item as run_viseval_pi  # noqa: E402

sys.path.insert(0, str(REPO / "evaluation/tools"))
from batch import QuotaStop, batch_dir, load_records, run_batch  # noqa: E402
from delivery import _load_isolation  # noqa: E402

CONFIG = REPO / "backend/config.yaml"
REAL_DB = REPO / "backend/data/system/conversations.db"
ONLY_CHOICES = ("corpus54/pi", "viseval150/framework", "viseval150/pi")


def _mtime(path: Path):
    return path.stat().st_mtime if path.is_file() else None


def _prepare_isolated_db(batch_root: Path) -> None:
    """Create the isolated tables before any item runs."""
    import sqlite3

    import pipeline_runs.db as run_db
    import tools.database as database

    root = Path(batch_root).resolve()
    database._close_connection()
    run_db._close_connection()
    for label, path in (("conversations", database.DB_PATH), ("pipeline_runs", run_db._DB_PATH)):
        if not str(path).startswith(str(root)):
            raise RuntimeError(f"{label} db is not isolated: {path}")
    database.init_db()
    run_db.init_pipeline_runs_db()
    with sqlite3.connect(str(database.DB_PATH)) as conn:
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    missing = {"conversations", "pipeline_runs"} - names
    if missing:
        raise RuntimeError(f"isolated tables missing: {sorted(missing)}")


def _run_pi(experiment, items, template, pacer, base_url, query_for):
    import run_item

    folder = batch_dir(experiment, PI, "codestral-latest")
    _agent_dir(folder / "agent_dir", base_url)
    run_item.AGENT = folder / "agent_dir"
    isolation = _load_isolation()
    isolation.install(folder / "delivery")
    os.environ["MISTRAL_BASE_URL"] = base_url + "/v1"
    _prepare_isolated_db(folder / "delivery")

    def run_one(item_id: str):
        if template == "explore.txt":
            record = run_pi_item(
                item_id, REPO / "data/vega_datasets" / item_id,
                template, "", folder / "work" / item_id, pacer, isolation, experiment,
            )
        else:
            record = run_viseval_pi(item_id, folder / "work" / item_id, pacer, isolation)
        print(json.dumps({"experiment": experiment, "item": item_id, "shippable": record["shippable"], "cost": record["list_price_cost"], "wall": record["wall_seconds"]}), flush=True)
        return record

    return run_batch(folder, items, run_one), folder


def _run_framework(items, pacer, base_url: str):
    folder = batch_dir("viseval150", FRAMEWORK, "codestral-latest")
    isolation = _load_isolation()
    isolation.install(folder / "delivery")
    # env_loader's dotenv override runs during the import above and replaces this.
    os.environ["MISTRAL_BASE_URL"] = base_url + "/v1"
    _prepare_isolated_db(folder / "delivery")
    usage = sys.modules["usage_capture"]
    usage.install_invoke_bindings()
    apply_evaluation_routing()

    def run_one(item_id: str):
        record = run_framework_item(item_id, folder / "work" / item_id, pacer, isolation, usage)
        print(json.dumps({"experiment": "viseval150", "system": "framework", "item": item_id, "shippable": record["shippable"], "vis": record["vis_eval"], "cost": record["list_price_cost"], "wall": record["wall_seconds"]}), flush=True)
        return record

    return run_batch(folder, items, run_one), folder


def _agents(folder: Path) -> dict:
    found = {}
    bad = []
    for path in sorted((folder / "work").glob("*/agents.json")) if (folder / "work").is_dir() else []:
        data = json.loads(path.read_text(encoding="utf-8"))
        for name, models in data.items():
            found.setdefault(name, set()).update(models)
            for model in models:
                if "codestral" not in model:
                    bad.append({"item": path.parent.name, "agent": name, "model": model})
    return {"agents": {name: sorted(models) for name, models in found.items()}, "not_codestral": bad}


def _matplotlib_family(library: str | None) -> bool:
    low = (library or "").lower()
    return "matplotlib" in low or "seaborn" in low


def _matplotlib_vis(records: list[dict]) -> dict:
    """Secondary matplotlib/seaborn-only row. Drops other libraries."""
    scored = [row for row in records if row.get("vis_eval")]
    kept = [row for row in scored if _matplotlib_family(row.get("library"))]

    def counts(rows, field):
        values = [(row["vis_eval"] or {}).get(field) for row in rows]
        return {"n": len(rows), "true": values.count(True), "false": values.count(False), "null": values.count(None)}

    return {
        "n": len(kept),
        "excluded": len(scored) - len(kept),
        "validity": counts(kept, "validity"),
        "legality": counts(kept, "legality"),
        "layout": counts(kept, "layout"),
    }


def _parsing_artifacts() -> list[dict]:
    path = REPO / "results/analysis/pilot_diagnosis/facts.json"
    if not path.is_file():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    found = []
    for row in rows:
        for system in ("framework", "pi"):
            if (row.get(system) or {}).get("legality_flipped"):
                found.append({"item": row["item"], "system": system})
    return found


def _report(batches: dict, pacer, clock: float, config_before: bytes, db_before) -> dict:
    rows = {}
    pilot_cost = 0.0
    projected = 0.0
    full_n = {"corpus54/pi": 54, "viseval150/framework": 150, "viseval150/pi": 150}
    for key, folder in batches.items():
        records = load_records(folder)
        cost = sum(row["list_price_cost"] for row in records)
        pilot_cost += cost
        mean = cost / len(records) if records else 0.0
        projected += mean * full_n[key]
        rows[key] = {
            "n": len(records),
            "shippable": sum(1 for row in records if row["shippable"]),
            "vis_eval": [
                {
                    "item_id": row["item_id"],
                    "validity": (row["vis_eval"] or {}).get("validity"),
                    "legality": (row["vis_eval"] or {}).get("legality"),
                    "layout": (row["vis_eval"] or {}).get("layout"),
                    "library": row["library"],
                    "scaffold": row["scaffold"],
                    "attempts": row["attempts"],
                    "regenerations": row["regenerations"],
                    "reliability_round": row["reliability_round"],
                    "first_pass": row["first_pass"],
                    "tokens": row["tokens"],
                    "list_price_cost": row["list_price_cost"],
                    "wall_seconds": row["wall_seconds"],
                    "rate_limit_wait_seconds": row["rate_limit_wait_seconds"],
                    "image_block": row["image_block"],
                    "flagged_shell": row["flagged_shell"],
                    "thinking_wire": row["thinking_wire"],
                    "stop_reason": row["stop_reason"],
                    "failure_cause": row["failure_cause"],
                    "model_version": row["model_version"],
                    "capture_redo": row.get("capture_redo"),
                }
                for row in records
            ],
            "list_price_cost": cost,
            "billed_cost": sum(row["billed_cost"] for row in records),
            "wall_seconds": sum(row["wall_seconds"] for row in records),
            "rate_limit_wait_seconds": sum(row["rate_limit_wait_seconds"] for row in records),
            "projected_full_list_price": mean * full_n[key],
            "vis_excluding_non_matplotlib": _matplotlib_vis(records),
        }
    allowance = 10.0
    used_before = 0.01
    return {
        "clock_seconds": round(clock, 1),
        "pace_requests": pacer.requests,
        "pace_wait_seconds": round(pacer.waited, 3),
        "request_models": sorted(set(pacer.request_models)),
        "response_models": sorted(set(pacer.response_models)),
        "provider_image_blocks": pacer.image_blocks,
        "parsing_artifacts": _parsing_artifacts(),
        "systems": rows,
        "pilot_list_price_cost": pilot_cost,
        "projected_paired_list_price": projected,
        "monthly_allowance_usd": allowance,
        "used_before_usd": used_before,
        "projected_against_allowance": projected + used_before,
        "config_unchanged": CONFIG.read_bytes() == config_before,
        "real_db_unchanged": _mtime(REAL_DB) == db_before,
    }


def main(limit: int | None = None, report_name: str = "paired_runs.json", only: str | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Paired corpus54 Pi and VisEval framework/Pi batches (resume-safe)."
    )
    parser.add_argument("--limit", type=int, default=None, help="Cap items per batch.")
    parser.add_argument(
        "--only",
        choices=ONLY_CHOICES,
        default=None,
        help="Run a single batch instead of all three.",
    )
    args = parser.parse_args()
    if args.limit is not None:
        limit = args.limit
    if args.only is not None:
        only = args.only

    version = code_version()
    if not version["backend_diff_empty"]:
        raise SystemExit("backend diff is not empty")
    load_env()
    if not (os.environ.get("MISTRAL_API_KEY") or "").strip():
        raise SystemExit(
            "MISTRAL_API_KEY is not set. Copy .env.example to .env and set MISTRAL_API_KEY "
            "before re-running experiments."
        )
    os.environ["MPLBACKEND"] = "Agg"
    config_before = CONFIG.read_bytes()
    db_before = _mtime(REAL_DB)
    server, pacer = serve(float(__import__("yaml").safe_load(
        (REPO / "evaluation/config/providers.yaml").read_text()
    )["mistral"]["pacing_requests_per_second"]))
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    os.environ["MISTRAL_BASE_URL"] = base_url + "/v1"
    t0 = time.perf_counter()
    batches = {}
    stopped = None
    expected = {
        "corpus54/pi": len(corpus_items(limit)),
        "viseval150/framework": len(viseval150_items(limit)),
        "viseval150/pi": len(viseval150_items(limit)),
    }
    steps = (
        ("corpus54/pi", lambda: _run_pi("corpus54", corpus_items(limit), "explore.txt", pacer, base_url, None)),
        ("viseval150/framework", lambda: _run_framework(viseval150_items(limit), pacer, base_url)),
        ("viseval150/pi", lambda: _run_pi("viseval150", viseval150_items(limit), "viseval.txt", pacer, base_url, None)),
    )
    if only:
        steps = tuple(step for step in steps if step[0] == only)
        expected = {only: expected[only]}
    try:
        for label, step in steps:
            result, folder = step()
            batches[label] = folder
            if result.get("stopped"):
                stopped = {"system": label, "item": result["stopped"]}
                break
    finally:
        server.shutdown()
    report = _report(batches, pacer, time.perf_counter() - t0, config_before, db_before)
    if "viseval150/framework" in report["systems"]:
        report["framework_agents"] = _agents(batch_dir("viseval150", FRAMEWORK, "codestral-latest"))
    done = {key: report["systems"][key]["n"] for key in report["systems"]}
    report["done"] = done
    report["expected"] = expected
    report["stopped"] = stopped
    out = REPO / "results/analysis" / report_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"done": done, "expected": expected, "stopped": stopped, "list_price": report["pilot_list_price_cost"]}, indent=2))
    if not report["config_unchanged"] or not report["real_db_unchanged"]:
        raise SystemExit("config.yaml or conversations.db changed")
    if stopped:
        print(f"quota or rate-limit stop on {stopped['system']} at {stopped['item']}. done {done}. The same command resumes.", flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
