#!/usr/bin/env python3
"""Corpus54 Pi runner. Explore template, no goal text. Resumable via batch.py."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from pilot_common import (
    DATA,
    REPO,
    TOOLS,
    corpus_items,
    empty_record,
    finish,
    is_quota,
    library_of,
    model_version,
    redact,
)
from pace_proxy import serve

sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "evaluation/baseline_pi"))

import run_item  # noqa: E402
from batch import QuotaStop, batch_dir, run_batch  # noqa: E402
from delivery import _load_isolation, score_chart  # noqa: E402

EXPERIMENT = "corpus54"
SYSTEM = "pi"


def _agent_dir(folder: Path, base_url: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "auth.json").write_text("{}\n", encoding="utf-8")
    (folder / "settings.json").write_text(
        json.dumps({
            "retry": {"enabled": False, "provider": {"maxRetries": 2}},
            "images": {"blockImages": True},
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    (folder / "models.json").write_text(
        json.dumps({
            "providers": {
                "mistral": {
                    "baseUrl": base_url,
                    "modelOverrides": {"codestral-latest": {"maxTokens": 16384}},
                }
            }
        }, indent=2) + "\n",
        encoding="utf-8",
    )


def _pi_tokens(events: Path) -> tuple[dict, list[str], str | None]:
    tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    versions: list[str] = []
    thinking = None
    if not events.is_file():
        return tokens, versions, thinking
    for line in events.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("type") != "message_end":
            continue
        message = event.get("message") or {}
        if message.get("role") != "assistant":
            continue
        usage = message.get("usage") or {}
        tokens["input"] += int(usage.get("input") or 0)
        tokens["output"] += int(usage.get("output") or 0)
        tokens["cache_read"] += int(usage.get("cacheRead") or 0)
        tokens["cache_write"] += int(usage.get("cacheWrite") or 0)
        versions.append(str(message.get("model") or ""))
        for block in message.get("content") or []:
            if isinstance(block, dict) and block.get("type") in ("thinking", "reasoning"):
                thinking = "present"
    return tokens, versions, thinking


def run_pi_item(item_id: str, data_path: Path, template: str, query: str, out: Path, pacer, isolation, experiment: str) -> dict:
    before = pacer.waited
    images_before = pacer.image_blocks
    summary = run_item.run_one(argparse.Namespace(
        data=str(data_path),
        out=str(out),
        prompt_text="",
        template=template,
        goal="",
        query=query,
        provider="mistral",
        model="codestral-latest",
        tools="read,bash,edit,write",
        pi_bin="",
        wall=run_item.WALL_S,
        max_calls=run_item.MAX_CALLS,
        max_chart=run_item.MAX_CHART_EXEC,
    ))
    stderr = (out / "stderr.txt").read_text(encoding="utf-8", errors="replace") if (out / "stderr.txt").is_file() else ""
    if is_quota(stderr) or is_quota(json.dumps(summary)):
        raise QuotaStop(redact(stderr or summary.get("stop_reason") or "rate limit"))
    if pacer.image_blocks > images_before:
        raise RuntimeError(f"{item_id}: provider request contained an image block")
    tokens, versions, thinking = _pi_tokens(out / "events.jsonl")
    chart = out / "work" / "chart.py"
    code = chart.read_text(encoding="utf-8") if chart.is_file() else ""
    delivered = score_chart(code, data_path, isolation, item_id) if code else {"shippable": False, "error": "no chart.py"}
    record = empty_record(experiment, SYSTEM, item_id)
    record["model_version"] = model_version(versions)
    record["shippable"] = bool(delivered["shippable"])
    record["failure_cause"] = None if record["shippable"] else redact(delivered.get("error") or summary["stop_reason"])
    record["attempts"] = int(summary["chart_executions"])
    record["regenerations"] = max(0, int(summary["chart_executions"]) - 1)
    record["first_pass"] = record["shippable"] and int(summary["chart_executions"]) <= 1
    record["scaffold"] = False
    record["library"] = library_of(code)
    record["wall_seconds"] = max(0.0, float(summary["wall_s"]) - (pacer.waited - before))
    record["rate_limit_wait_seconds"] = round(pacer.waited - before, 3)
    record["tokens"]["chart"] = tokens
    record["image_block"] = False
    record["flagged_shell"] = bool(summary["flagged_commands"])
    record["thinking_wire"] = thinking
    record["stop_reason"] = summary["stop_reason"]
    return finish(record)


def main(limit: int = 10) -> dict:
    load_env = __import__("pilot_common", fromlist=["load_env"]).load_env
    load_env()
    import os
    server, pacer = serve(1.5)
    host, port = server.server_address
    os.environ["MISTRAL_BASE_URL"] = f"http://{host}:{port}/v1"
    folder = batch_dir(EXPERIMENT, SYSTEM, "codestral-latest")
    _agent_dir(folder / "agent_dir", f"http://{host}:{port}")
    run_item.AGENT = folder / "agent_dir"
    isolation = _load_isolation()
    isolation.install(folder / "delivery")
    items = corpus_items(limit)

    def run_one(item_id: str) -> dict:
        return run_pi_item(
            item_id, DATA / item_id, "explore.txt", "",
            folder / "work" / item_id, pacer, isolation, EXPERIMENT,
        )

    try:
        return run_batch(folder, items, run_one)
    finally:
        server.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Corpus54 Pi batch runner.")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    from pilot_common import load_env

    load_env()
    t0 = time.perf_counter()
    result = main(args.limit)
    result["clock_seconds"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(result, indent=2))
