#!/usr/bin/env python3
"""Repair-work stats for the three recorded framework batches. Read only.

The Mistral JSONL is read with git show and is not written back.
"""
from __future__ import annotations

import csv
import json
import statistics
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = "paper/visxgenai2026/eval/results/"
RUNS = REPO / "backend/data/pipeline_runs"
OUT = REPO / "results/corpus54/framework"
NOTES = REPO / "archive/evaluation_notes/docs/FROZEN_LOGS.md"
MISTRAL_REV = "fab12be^"

BATCHES = (
    {
        "id": "mistral_54x1",
        "title": "Mistral 54x1",
        "model": "mistral/codestral-latest",
        "source": "git",
        "rev": MISTRAL_REV,
        "path": RESULTS + "ver_runs_20260716T000805Z.jsonl",
        "expect_n": 54,
        "expect_nonship": 1,
    },
    {
        "id": "claude_54x1",
        "title": "Claude 54x1",
        "model": "anthropic/claude-sonnet-5",
        "source": "file",
        "path": RESULTS + "ver_runs_claude-sonnet-5_20260723T185527Z.jsonl",
        "expect_n": 54,
        "expect_nonship": 0,
    },
    {
        "id": "claude_54x5",
        "title": "Claude 54x5",
        "model": "anthropic/claude-sonnet-5",
        "source": "file",
        "path": RESULTS
        + "claude-sonnet-5-lida54x5-20260814T033727Z/"
        + "ver_runs_claude-sonnet-5-lida54x5-20260814T033727Z_20260814T033735Z.jsonl",
        "expect_n": 270,
        "expect_nonship": 3,
    },
)

CSV_FIELDS = (
    "dataset",
    "goal_index",
    "run_id",
    "conversation_id",
    "status",
    "codegen_status",
    "ver_ship_fail",
    "cause",
    "failure_codes",
    "reliability_round",
    "total_attempts",
    "regeneration_count",
    "first_pass_success",
    "scaffold",
    "strategies",
    "wall_seconds",
    "pre_codegen_events",
    "pre_codegen_prompt",
    "pre_codegen_candidates",
    "pre_codegen_total",
    "final_usage_total",
)


def load_jsonl(spec: dict) -> list[dict]:
    if spec["source"] == "git":
        out = subprocess.run(
            ["git", "show", f"{spec['rev']}:{spec['path']}"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    else:
        out = (REPO / spec["path"]).read_text(encoding="utf-8")
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def load_doc(row: dict) -> dict | None:
    path = RUNS / row["conversation_id"] / f"{row['run_id']}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def cause(row: dict) -> str:
    if not row.get("ver_ship_fail"):
        return ""
    error = row.get("error") or ""
    if row.get("status") == "failed" or "overloaded_error" in error:
        return "API error"
    if row.get("codegen_status") == "failure" or row.get("failure_codes"):
        return "code failure"
    return "unclassified"


def pre_codegen(doc: dict | None) -> tuple[int, int, int, int]:
    if not doc:
        return 0, 0, 0, 0
    events = prompt = candidates = total = 0
    for event in doc.get("events") or []:
        if event.get("kind") != "telemetry":
            continue
        usage = (event.get("payload") or {}).get("usage_metadata") or {}
        if not any(usage.get(key) for key in ("prompt_token_count", "candidates_token_count", "total_token_count")):
            continue
        events += 1
        prompt += int(usage.get("prompt_token_count") or 0)
        candidates += int(usage.get("candidates_token_count") or 0)
        total += int(usage.get("total_token_count") or 0)
    return events, prompt, candidates, total


def reliability_round(doc: dict | None) -> int | None:
    if not doc:
        return None
    final = doc.get("final") or {}
    if "reliability_round" in final and final.get("reliability_round") is not None:
        return int(final["reliability_round"])
    for event in reversed(doc.get("events") or []):
        if event.get("kind") != "codegen_diagnostic":
            continue
        value = (event.get("payload") or {}).get("reliability_round")
        if value is not None:
            return int(value)
    return None


def num(doc: dict | None, key: str):
    if not doc:
        return None
    value = (doc.get("final") or {}).get(key)
    if value is None:
        return None
    return int(value)


def first_pass(doc: dict | None):
    if not doc:
        return None
    outcome = (doc.get("meta") or {}).get("codegen_outcome") or {}
    if "first_pass_success" in outcome:
        return bool(outcome["first_pass_success"])
    return None


def strategies(doc: dict | None) -> list[str]:
    if not doc:
        return []
    return list((doc.get("final") or {}).get("strategies_applied") or [])


def scaffold(row: dict, applied: list[str]) -> bool:
    if row.get("codegen_status") == "fallback_success":
        return True
    return any(name in ("final_fallback", "final_fallback_failed") for name in applied)


def wall_seconds(doc: dict | None) -> float | None:
    if not doc or not doc.get("created_at") or not doc.get("updated_at"):
        return None
    start = datetime.fromisoformat(doc["created_at"])
    end = datetime.fromisoformat(doc["updated_at"])
    return (end - start).total_seconds()


def final_usage(doc: dict | None):
    if not doc:
        return None
    usage = (doc.get("final") or {}).get("usage_metadata") or {}
    if "total_token_count" not in usage:
        return None
    return int(usage.get("total_token_count") or 0)


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None, "max": None}
    return {
        "n": len(values),
        "mean": float(statistics.fmean(values)),
        "median": float(statistics.median(values)),
        "max": float(max(values)),
    }


def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def md_table(headers: list[str], rows: list[list]) -> str:
    head = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(cell(item) for item in row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def status_label(value) -> str:
    if value == "":
        return "(empty)"
    if value is None:
        return "(missing)"
    return str(value)


def build(spec: dict) -> dict:
    rows = load_jsonl(spec)
    records = []
    missing_docs = 0
    for row in rows:
        doc = load_doc(row)
        if doc is None:
            missing_docs += 1
        applied = strategies(doc)
        events, prompt, candidates, total = pre_codegen(doc)
        records.append({
            "dataset": row.get("dataset"),
            "goal_index": row.get("goal_index", ""),
            "run_id": row.get("run_id"),
            "conversation_id": row.get("conversation_id"),
            "status": row.get("status"),
            "codegen_status": row.get("codegen_status"),
            "ver_ship_fail": bool(row.get("ver_ship_fail")),
            "cause": cause(row),
            "failure_codes": ";".join(row.get("failure_codes") or []),
            "reliability_round": reliability_round(doc),
            "total_attempts": num(doc, "total_attempts"),
            "regeneration_count": num(doc, "regeneration_count"),
            "first_pass_success": first_pass(doc),
            "scaffold": scaffold(row, applied),
            "strategies": ";".join(applied),
            "wall_seconds": wall_seconds(doc),
            "pre_codegen_events": events,
            "pre_codegen_prompt": prompt,
            "pre_codegen_candidates": candidates,
            "pre_codegen_total": total,
            "final_usage_total": final_usage(doc),
            "error": row.get("error") or "",
        })
    n = len(records)
    nonship = [rec for rec in records if rec["ver_ship_fail"]]
    if n != spec["expect_n"] or len(nonship) != spec["expect_nonship"]:
        raise SystemExit(
            f"{spec['id']}: n={n} non-shippable={len(nonship)}, "
            f"expected {spec['expect_n']} and {spec['expect_nonship']}"
        )
    if missing_docs:
        raise SystemExit(f"{spec['id']}: {missing_docs} run docs missing")
    return {
        "spec": spec,
        "records": records,
        "n": n,
        "nonship": nonship,
        "codegen_status": Counter(status_label(rec["codegen_status"]) for rec in records),
        "rounds": Counter(status_label(rec["reliability_round"]) for rec in records),
        "attempts": summarize([rec["total_attempts"] for rec in records if rec["total_attempts"] is not None]),
        "regen": summarize([rec["regeneration_count"] for rec in records if rec["regeneration_count"] is not None]),
        "attempts_missing": sum(rec["total_attempts"] is None for rec in records),
        "regen_missing": sum(rec["regeneration_count"] is None for rec in records),
        "first_pass_true": sum(rec["first_pass_success"] is True for rec in records),
        "first_pass_present": sum(rec["first_pass_success"] is not None for rec in records),
        "scaffold": sum(rec["scaffold"] for rec in records),
        "fallback_success": sum(rec["codegen_status"] == "fallback_success" for rec in records),
        "strategies": Counter(rec["strategies"] or "(none)" for rec in records),
        "failure_codes": Counter(rec["failure_codes"] or "(none)" for rec in records),
        "wall": summarize([rec["wall_seconds"] for rec in records if rec["wall_seconds"] is not None]),
        "wall_missing": sum(rec["wall_seconds"] is None for rec in records),
        "prompt": sum(rec["pre_codegen_prompt"] for rec in records),
        "candidates": sum(rec["pre_codegen_candidates"] for rec in records),
        "tokens": sum(rec["pre_codegen_total"] for rec in records),
        "token_events": sum(rec["pre_codegen_events"] for rec in records),
        "runs_with_tokens": sum(rec["pre_codegen_total"] > 0 for rec in records),
        "final_usage_nonzero": sum((rec["final_usage_total"] or 0) > 0 for rec in records),
    }


def write_csv(batch: dict) -> None:
    path = OUT / f"{batch['spec']['id']}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for rec in batch["records"]:
            writer.writerow(rec)


def counter_text(counter: Counter) -> str:
    parts = [f"{key}: {counter[key]}" for key in sorted(counter, key=lambda item: (item == "(missing)", str(item)))]
    return "; ".join(parts)


def stat_row(batch: dict, summary: dict, missing: int) -> list:
    return [
        batch["spec"]["title"],
        summary["n"],
        missing,
        summary["mean"],
        summary["median"],
        summary["max"],
    ]


def render(batches: list[dict]) -> str:
    overview = []
    rounds = []
    repair = []
    passes = []
    walls = []
    tokens = []
    failures = []
    bad = []
    for batch in batches:
        title = batch["spec"]["title"]
        n = batch["n"]
        overview.append([
            title,
            n,
            f"{len(batch['nonship'])}/{n}",
            counter_text(batch["codegen_status"]),
        ])
        rounds.append([title, counter_text(batch["rounds"])])
        repair.append([
            title,
            batch["attempts"]["n"],
            batch["attempts_missing"],
            batch["attempts"]["mean"],
            batch["attempts"]["median"],
            batch["attempts"]["max"],
            batch["regen"]["mean"],
            batch["regen"]["median"],
            batch["regen"]["max"],
        ])
        passes.append([
            title,
            f"{batch['first_pass_true']}/{batch['first_pass_present']}",
            batch["fallback_success"],
            batch["scaffold"],
            counter_text(batch["strategies"]),
        ])
        walls.append([
            title,
            batch["wall"]["n"],
            batch["wall_missing"],
            batch["wall"]["median"],
            batch["wall"]["mean"],
            batch["wall"]["max"],
        ])
        tokens.append([
            title,
            batch["runs_with_tokens"],
            batch["token_events"],
            batch["prompt"],
            batch["candidates"],
            batch["tokens"],
            batch["final_usage_nonzero"],
        ])
        failures.append([title, counter_text(batch["failure_codes"])])
        for rec in batch["nonship"]:
            bad.append([
                title,
                rec["dataset"],
                rec["goal_index"],
                rec["cause"],
                status_label(rec["codegen_status"]),
                rec["failure_codes"] or "(none)",
                rec["status"],
            ])
    lines = [
        "# Recorded logs",
        "",
        "Repair work for the three recorded framework batches (the parity decisions doc). Computed by `evaluation/tools/recorded_logs.py` from the stored JSONL rows and `pipeline-run docs not shipped here; ` run docs. No batch was re-run. The Mistral JSONL is read with `an archived JSONL path not shipped here",
        "",
        "Non-shippable means `ver_ship_fail` is true. That count is 1/54, 0/54, and 3/270.",
        "",
        "## Batch totals",
        "",
        md_table(["Batch", "n", "Non-shippable", "codegen_status"], overview),
        "",
        "## Reliability round",
        "",
        "`final.reliability_round`. The Claude 54x5 `(missing)` row is the failed budgets run, which never reached codegen.",
        "",
        md_table(["Batch", "Round counts"], rounds),
        "",
        "## Attempts and regenerations",
        "",
        "From `final.total_attempts` and `final.regeneration_count`. Mean, median, and max skip runs where the field is absent. Median is the statistical median.",
        "",
        md_table(
            ["Batch", "n with attempts", "attempts missing", "attempts mean", "attempts median", "attempts max", "regen mean", "regen median", "regen max"],
            repair,
        ),
        "",
        "## First pass and scaffold",
        "",
        "First-pass success is `meta.codegen_outcome.first_pass_success`. `fallback_success` is the codegen status. Scaffold strategy counts runs whose `final.strategies_applied` contains `final_fallback` or `final_fallback_failed`, including a failed scaffold.",
        "",
        md_table(["Batch", "First-pass success", "fallback_success", "Scaffold strategy", "strategies_applied"], passes),
        "",
        "## Final failure codes",
        "",
        "From the JSONL `failure_codes` list. `(none)` is an empty list.",
        "",
        md_table(["Batch", "Codes"], failures),
        "",
        "## Wall time per run (seconds)",
        "",
        "`updated_at` minus `created_at` on the run doc.",
        "",
        md_table(["Batch", "n", "missing", "median", "mean", "max"], walls),
        "",
        "## Pre-codegen tokens",
        "",
        "Sum of telemetry events whose `usage_metadata` has a non-zero prompt, candidates, or total count. `meta.llm_summary.usage` is the summary call and is not included. `final.usage_metadata.total_token_count` is the codegen field and is 0 on every run in these batches.",
        "",
        md_table(
            ["Batch", "runs with tokens", "telemetry events", "prompt", "candidates", "total", "runs with nonzero final.usage"],
            tokens,
        ),
        "",
        "## Non-shippable runs",
        "",
        "Cause is `API error` when the run status is `failed` or the error is an Anthropic `overloaded_error`. Cause is `code failure` when codegen status is `failure` or `failure_codes` is non-empty.",
        "",
        md_table(
            ["Batch", "Dataset", "Goal", "Cause", "codegen_status", "failure_codes", "status"],
            bad,
        ),
        "",
        "## Fields that are not in the logs",
        "",
        "- **Codegen tokens.** Not logged. `final.usage_metadata.total_token_count` is 0 on every run above (`runs with nonzero final.usage` is 0). The token totals in the table are pre-codegen telemetry only.",
        "- **Call counts.** Not a field. Thought text mentions some harness attempts; compression, transport retries, and synthesizer calls are not counted. This script does not derive a call count.",
        "- **Cost.** Not a field. Prices for later runs are in `evaluation/config/prices.yaml`. They are not applied here, because the codegen tokens those prices would multiply are absent.",
        "",
        "## Prices file",
        "",
        "`evaluation/config/prices.yaml` holds per-million-token rates checked on 2026-10-18. Claude Sonnet 5 cache write is null because the Anthropic page lists separate 5-minute and 1-hour write rates. Codestral cache write is null because the Mistral page does not list one. The readability judge block is empty because the parity decisions doc is pending.",
        "",
        "## Output files",
        "",
        "- `results/corpus54/framework/mistral_54x1.csv`",
        "- `results/corpus54/framework/claude_54x1.csv`",
        "- `results/corpus54/framework/claude_54x5.csv`",
        "- `results/corpus54/framework/tables.md`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    batches = [build(spec) for spec in BATCHES]
    for batch in batches:
        write_csv(batch)
    text = render(batches)
    NOTES.write_text(text, encoding="utf-8")
    (OUT / "tables.md").write_text(text, encoding="utf-8")
    for batch in batches:
        print(
            f"{batch['spec']['id']}: n={batch['n']} "
            f"nonship={len(batch['nonship'])}/{batch['n']} "
            f"rounds={dict(batch['rounds'])} "
            f"scaffold={batch['scaffold']} "
            f"first_pass={batch['first_pass_true']}/{batch['first_pass_present']}"
        )


if __name__ == "__main__":
    main()
