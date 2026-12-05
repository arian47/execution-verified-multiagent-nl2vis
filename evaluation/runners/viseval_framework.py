#!/usr/bin/env python3
"""VisEval framework runner. codestral-latest via the cached config. Layout check on, no judge."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from pilot_common import (
    REPO,
    empty_record,
    finish,
    is_quota,
    is_server,
    library_of,
    model_version,
    redact,
    viseval150_spec,
    score_vis,
    apply_evaluation_routing,
)

EXPERIMENT = "viseval150"
SYSTEM = "framework"


def _code(final: dict) -> str:
    text = str((final or {}).get("code") or "").strip()
    if text:
        return text
    response = str((final or {}).get("response_text") or "")
    if "```" in response:
        parts = response.split("```")
        if len(parts) >= 2:
            body = parts[-2]
            lines = body.splitlines()
            if lines and lines[0].strip().lower() in ("python", "py"):
                return "\n".join(lines[1:]).strip()
            return body.strip()
    return response.strip()


def _sum_usage(rows: list[dict]) -> tuple[dict, dict, list[str]]:
    chart = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    summary = dict(chart)
    versions = []
    for row in rows:
        target = summary if row.get("call_role") == "run_summary" else chart
        cached = int(row.get("cache_read_tokens") or 0)
        prompt = int(row.get("input_tokens") or 0)
        target["input"] += max(0, prompt - cached)
        target["output"] += int(row.get("output_tokens") or 0)
        target["cache_read"] += cached
        target["cache_write"] += int(row.get("cache_write_tokens") or 0)
        versions.append(str(row.get("response_model") or row.get("model") or ""))
    return chart, summary, versions


async def _execute(item_id: str, spec: dict) -> dict:
    from agentic.core.main_orchestrator import AgentPipeline
    from agentic.core.pipeline_run_options import PipelineRunOptions
    from pipeline_runs.db import init_pipeline_runs_db
    from pipeline_runs.store import get_run
    from pipeline_runs.summary import deterministic_run_summary

    init_pipeline_runs_db()
    files = [
        {"name": Path(path).name, "content": Path(path).read_text(encoding="utf-8", errors="replace")}
        for path in spec["tables"]
    ]
    request = spec["nl_queries"][0] + " Use matplotlib."
    options = PipelineRunOptions(force_intent="dataset_with_goal")
    gen = AgentPipeline().execute(
        user_request=request,
        files=files,
        provider=None,
        model_override=None,
        conversation_id=f"viseval150-{item_id}-{int(time.time())}",
        history=[],
        path="MANUAL",
        run_options=options,
    )
    final = failed = None
    async for line in gen:
        line = (line or "").strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if data.get("status") == "complete":
            final = data
        if data.get("status") == "failed":
            failed = data
    run_id = (final or failed or {}).get("run_id") or (final or failed or {}).get("pipeline_run_id") or ""
    doc = get_run(run_id) if run_id else None
    summary = deterministic_run_summary(doc) if doc else {}
    return {"final": final, "failed": failed, "doc": doc, "summary": summary}


def run_item(item_id: str, out: Path, pacer, isolation, usage) -> dict:
    spec = viseval150_spec(item_id)
    last_error = ""
    payload = None
    for attempt in range(1, 4):
        before = pacer.waited
        usage.clear()
        isolation.begin_item(item_id.replace("@", "_") + f"-{attempt}")
        t0 = time.perf_counter()
        try:
            payload = asyncio.run(_execute(item_id, spec))
        except Exception as exc:
            text = redact(str(exc))
            if is_quota(text):
                from batch import QuotaStop
                raise QuotaStop(text)
            last_error = text
            if is_server(text) and attempt < 3:
                continue
            payload = {"final": None, "failed": {"error": text}, "doc": None, "summary": {}}
        error = redact(str((payload.get("failed") or {}).get("error") or ""))
        if is_quota(error):
            from batch import QuotaStop
            raise QuotaStop(error)
        if error and is_server(error) and attempt < 3 and (payload.get("doc") or {}).get("status") != "complete":
            last_error = error
            continue
        clock = time.perf_counter() - t0
        break
    else:
        payload = payload or {"final": None, "failed": {"error": last_error}, "summary": {}}
        clock = 0.0
        before = pacer.waited

    final = payload.get("final") or {}
    summary = payload.get("summary") or {}
    result = summary.get("result") or {}
    saved = ((payload.get("doc") or {}).get("final") or {})
    code = _code(final) or _code(saved)
    if not code:
        code = "raise RuntimeError('generation failed: no code')\n"
    out.mkdir(parents=True, exist_ok=True)
    calls = usage.records()
    (out / "calls.json").write_text(json.dumps(calls, indent=2, default=str) + "\n", encoding="utf-8")
    chart, run_summary, versions = _sum_usage(calls)
    shippable = bool(result.get("codegen_shippable"))
    status = str(result.get("codegen_status") or final.get("codegen_status") or "")
    strategies = final.get("strategies_applied") or []
    scaffold = status == "fallback_success" or any("fallback" in str(item) or "scaffold" in str(item) for item in strategies)
    record = empty_record(EXPERIMENT, SYSTEM, item_id)
    record["model_version"] = model_version(versions)
    record["shippable"] = shippable
    record["vis_eval"] = score_vis(code, spec, out / "viseval")
    record["failure_cause"] = None if shippable else redact(error or result.get("error") or last_error or status)
    doc = payload.get("doc")
    record["reliability_round"] = _last_int(final, "reliability_round")
    if record["reliability_round"] is None:
        record["reliability_round"] = _last_int(doc, "reliability_round")
    record["attempts"] = _last_int(final, "total_attempts")
    if record["attempts"] is None:
        record["attempts"] = _last_int(doc, "total_attempts")
    record["regenerations"] = _last_int(final, "regeneration_count")
    if record["regenerations"] is None:
        record["regenerations"] = _last_int(doc, "regeneration_count")
    record["first_pass"] = None if record["regenerations"] is None else bool(shippable and record["regenerations"] == 0)
    record["scaffold"] = bool(scaffold)
    record["library"] = library_of(code)
    record["wall_seconds"] = round(max(0.0, clock - (pacer.waited - before)), 3)
    record["rate_limit_wait_seconds"] = round(pacer.waited - before, 3)
    record["tokens"]["chart"] = chart
    record["tokens"]["run_summary"] = run_summary
    record["stop_reason"] = status or ("failed" if error else "complete")
    agents = {}
    for row in calls:
        agents.setdefault(str(row.get("agent_name") or ""), set()).add(str(row.get("model") or ""))
    (out / "agents.json").write_text(
        json.dumps({name: sorted(models) for name, models in agents.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    return finish(record)


def _last_int(obj, key, found=None):
    if isinstance(obj, dict):
        if key in obj and isinstance(obj[key], int) and not isinstance(obj[key], bool):
            found = obj[key]
        for value in obj.values():
            found = _last_int(value, key, found)
    elif isinstance(obj, list):
        for value in obj:
            found = _last_int(value, key, found)
    return found
