"""
Outer reliability loop for Orchestrator-Worker codegen.

Keeps retrying with strategy rotation until sandbox execution produces
runnable, preview-ready code (or a verified deterministic fallback).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from agent_framework.core.state import PipelineState
from agent_framework.quality.languages import profile_from_worker_language
from agent_framework.quality.taxonomy import (
    OUTCOME_OK,
    TRANSPORT_OUTPUT_TRUNCATED,
    RetryBranch,
)
from agent_framework.utils.data_files import filenames_in_text
from agent_framework.utils.language import is_javascript
from agentic.core.config import (
    get_codegen_deliver_until_executable,
    get_codegen_reliability_max_rounds,
    get_codegen_reliability_max_total_attempts,
    get_codegen_reliability_wall_clock_sec,
)

logger = logging.getLogger(__name__)


@dataclass
class ReliabilityState:
    round: int = 0
    total_attempts: int = 0
    failure_code_counts: Dict[str, int] = field(default_factory=dict)
    last_gate: str = ""
    last_stderr: str = ""
    last_failure_code: str = ""
    strategies_applied: List[str] = field(default_factory=list)
    start_time: float = field(default_factory=time.monotonic)

    def record_failure(
        self,
        failure_codes: List[str],
        *,
        last_gate: str = "",
        stderr: str = "",
        attempts: int = 0,
    ) -> None:
        if last_gate:
            self.last_gate = last_gate
        if stderr:
            from agent_framework.quality.context_budget import synthesize_text_sync

            self.last_stderr = synthesize_text_sync(
                stderr or "",
                purpose="reliability loop: runtime stderr for repair",
                target_chars=500,
            )
        if attempts:
            self.total_attempts += attempts
        for code in failure_codes or []:
            if not code:
                continue
            self.failure_code_counts[code] = self.failure_code_counts.get(code, 0) + 1
            self.last_failure_code = code

    def should_escalate_strategy(self) -> bool:
        if not self.last_failure_code:
            return False
        return self.failure_code_counts.get(self.last_failure_code, 0) >= 3

    def elapsed_sec(self) -> float:
        return time.monotonic() - self.start_time


def classify_retry_branch(
    finish_reason: Optional[str],
    failure_code: str,
) -> RetryBranch:
    reason = (finish_reason or "").upper()
    code = (failure_code or "").upper()

    if reason in ("MAX_TOKENS", "LENGTH") or code == TRANSPORT_OUTPUT_TRUNCATED:
        return RetryBranch.CONTINUATION
    if code.startswith("TRANSPORT_"):
        return RetryBranch.FENCE_PLAN_THEN_BODY
    if code.startswith("STRUCTURAL_"):
        return RetryBranch.FULL_REGEN
    if code.startswith("EXECUTION_") or code.startswith("VERIFIER_"):
        return RetryBranch.MINIMAL_FIX
    return RetryBranch.ESCALATE_STRATEGY


def _extract_data_filename(
    file_section: str,
    data_files: Optional[List[Dict[str, Any]]],
) -> str:
    for item in data_files or []:
        if isinstance(item, dict) and item.get("name"):
            name = str(item["name"]).strip()
            if name:
                return name
    found = filenames_in_text(file_section)
    return found[0] if found else ""


def _extract_column_hints(file_section: str) -> tuple[Optional[str], Optional[str]]:
    cols = re.findall(
        r"(?:column|field|name)\s*[:=]\s*[`'\"]?(\w+)[`'\"]?",
        file_section or "",
        re.IGNORECASE,
    )
    if len(cols) >= 2:
        return cols[0], cols[1]
    if len(cols) == 1:
        return cols[0], None
    return None, None


def build_runnable_fallback(state: PipelineState) -> str:
    """Deterministic scaffold that loads data and renders a minimal chart."""
    data_files = list((state.telemetry or {}).get("data_files") or [])
    filename = _extract_data_filename(state.file_section or "", data_files)
    x_hint, y_hint = _extract_column_hints(state.file_section or "")
    if is_javascript(state.target_language):
        return _build_d3_fallback(filename)
    return _build_python_fallback(filename, x_hint, y_hint)


def _build_python_fallback(
    filename: str,
    x_hint: Optional[str],
    y_hint: Optional[str],
) -> str:
    x_expr = repr(x_hint) if x_hint else "df.columns[0]"
    y_expr = (
        repr(y_hint)
        if y_hint
        else "(df.columns[1] if len(df.columns) > 1 else df.columns[0])"
    )
    load = (
        f'df = pd.read_csv("{filename}")'
        if filename
        else 'df = pd.DataFrame({"label": ["A", "B", "C"], "value": [10, 24, 18]})'
    )
    return f'''import pandas as pd
import plotly.express as px

{load}
x_col = {x_expr}
y_col = {y_expr}
if pd.api.types.is_numeric_dtype(df[y_col]):
    fig = px.bar(df, x=x_col, y=y_col, title="Visualization")
else:
    fig = px.histogram(df, x=x_col, title="Visualization")
fig.show()
'''


def _build_d3_fallback(filename: str) -> str:
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Visualization</title>
  <script src="https://d3js.org/d3.v7.min.js"></script>
  <style>
    #visualization-root {{ width: 100%; min-height: 360px; font-family: sans-serif; }}
    .bar {{ fill: steelblue; }}
    .axis text {{ font-size: 12px; }}
  </style>
</head>
<body>
  <div id="visualization-root"></div>
  <script>
    const root = d3.select("#visualization-root");
    const width = 640;
    const height = 360;
    const margin = {{ top: 20, right: 20, bottom: 40, left: 50 }};
    const svg = root.append("svg").attr("width", width).attr("height", height);
    const data = [{{ label: "A", value: 10 }}, {{ label: "B", value: 24 }}, {{ label: "C", value: 18 }}];
    const x = d3.scaleBand().domain(data.map(d => d.label)).range([margin.left, width - margin.right]).padding(0.2);
    const y = d3.scaleLinear().domain([0, d3.max(data, d => d.value)]).nice().range([height - margin.bottom, margin.top]);
    svg.selectAll("rect").data(data).join("rect")
      .attr("class", "bar")
      .attr("x", d => x(d.label))
      .attr("y", d => y(d.value))
      .attr("width", x.bandwidth())
      .attr("height", d => y(0) - y(d.value));
    svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`).call(d3.axisBottom(x));
    svg.append("g").attr("transform", `translate(${{margin.left}},0)`).call(d3.axisLeft(y));
    // Data file context: {filename}
  </script>
</body>
</html>
'''


def build_escalation_patch(
    rel: ReliabilityState,
    state: PipelineState,
) -> Dict[str, Any]:
    """Build per-round reliability overrides applied via state.telemetry['reliability']."""
    round_num = rel.round
    patch: Dict[str, Any] = {"round": round_num}

    if round_num <= 1:
        patch["strategy_name"] = "standard"
        patch["retry_boost"] = 0
        return patch

    branch = classify_retry_branch(None, rel.last_failure_code)
    if rel.should_escalate_strategy():
        branch = RetryBranch.ESCALATE_STRATEGY

    if round_num == 2:
        patch["strategy_name"] = "boost_retries_fence"
        patch["retry_boost"] = 2
        patch["force_fence_remaining"] = 2
        patch["repair_goal_suffix"] = _build_repair_suffix(rel)
        patch["suggested_branch"] = branch.value
        return patch

    if round_num == 3:
        patch["strategy_name"] = "simplify_plan_logic_model"
        patch["retry_boost"] = 1
        patch["simplify_plan"] = True
        patch["use_logic_model"] = True
        patch["repair_goal_suffix"] = _build_repair_suffix(rel)
        patch["suggested_branch"] = branch.value
        return patch

    patch["strategy_name"] = "fallback_template"
    patch["use_fallback_template"] = True
    patch["suggested_branch"] = RetryBranch.FALLBACK_TEMPLATE.value
    return patch


def _build_repair_suffix(rel: ReliabilityState) -> str:
    parts = [
        "RELIABILITY REPAIR (prior attempt failed):",
        f"Last gate: {rel.last_gate or 'unknown'}.",
    ]
    if rel.last_failure_code:
        parts.append(f"Failure code: {rel.last_failure_code}.")
    if rel.last_stderr:
        from agent_framework.quality.context_budget import synthesize_text_sync

        excerpt = synthesize_text_sync(
            rel.last_stderr,
            purpose="reliability repair suffix: runtime excerpt",
            target_chars=300,
        )
        parts.append(f"Runtime excerpt: {excerpt}")
    parts.append(
        "Produce a complete runnable program that passes sandbox execution and renders a chart."
    )
    return "\n".join(parts)


def apply_reliability_patch(
    state: PipelineState,
    patch: Dict[str, Any],
) -> PipelineState:
    """Return a copy of state with reliability overrides in telemetry and goal/plan tweaks."""
    telemetry = dict(state.telemetry or {})
    telemetry["reliability"] = dict(patch)

    goal = state.goal
    suffix = patch.get("repair_goal_suffix")
    if suffix and patch.get("round", 0) > 1:
        goal = f"{goal.rstrip()}\n\n{suffix}"

    plan = state.plan
    if patch.get("simplify_plan"):
        plan = (
            "SIMPLIFIED PLAN: Single-file visualization only. "
            "One chart type (bar or line). Minimal styling. "
            "Complete runnable program with data load and fig.show() or equivalent.\n\n"
            + (plan or "")
        )

    style = state.style
    if patch.get("simplify_plan"):
        style = "Minimal readable labels. Default colors. No animations."

    file_contents = dict(state.file_contents or {})
    if patch.get("use_fallback_template"):
        fallback = build_runnable_fallback(state)
        primary = "viz.py" if (state.target_language or "python") == "python" else "index.html"
        file_contents[primary] = fallback

    return state.model_copy(
        update={
            "goal": goal,
            "plan": plan,
            "style": style,
            "file_contents": file_contents,
            "telemetry": telemetry,
        }
    )


async def verify_fallback_executable(
    code: str,
    state: PipelineState,
    data_files: Optional[List[Dict[str, Any]]],
) -> tuple[bool, str]:
    """Run harness gates on deterministic fallback code."""
    from agent_framework.quality.harness import CodegenHarness

    profile = profile_from_worker_language(state.target_language or "python")
    harness = CodegenHarness(execution_verify=True, merged_evaluators=False, judge_enabled=True)
    _, report, final_code = await harness.validate_extracted_source_async(
        code,
        profile,
        goal=state.goal,
        file_context=state.file_section or "",
        data_files=data_files,
    )
    if report.shippable and final_code:
        return True, final_code
    return False, final_code or code


def _budget_exhausted(rel: ReliabilityState) -> bool:
    wall = get_codegen_reliability_wall_clock_sec()
    if wall > 0 and rel.elapsed_sec() >= wall:
        return True
    return rel.total_attempts >= get_codegen_reliability_max_total_attempts()


def _attach_reliability_meta(result: Any, rel: ReliabilityState) -> Any:
    result.reliability_round = rel.round
    result.total_attempts = rel.total_attempts
    result.strategies_applied = list(rel.strategies_applied)
    return result


async def run_pipeline_with_reliability(
    run_once: Callable[..., Any],
    *,
    state: PipelineState,
    max_loops: int,
    stream_callback: Optional[Callable[[str], None]] = None,
    diagnostic_hook: Optional[Callable] = None,
    data_files: Optional[List[Dict[str, Any]]] = None,
) -> Any:
    """
    Outer loop: run full pipeline passes with escalation until shippable or fallback.
    ``run_once`` is ``_run_pipeline_once`` from main.py.
    """
    from agent_framework.main import CodegenResult

    if not get_codegen_deliver_until_executable():
        return await run_once(
            state=state,
            max_loops=max_loops,
            stream_callback=stream_callback,
            diagnostic_hook=diagnostic_hook,
            data_files=data_files,
        )

    rel = ReliabilityState()
    max_rounds = get_codegen_reliability_max_rounds()
    last_result: Optional[Any] = None

    for round_num in range(1, max_rounds + 1):
        rel.round = round_num
        patch = build_escalation_patch(rel, state)
        patched = apply_reliability_patch(state, patch)
        strategy = patch.get("strategy_name", f"round_{round_num}")
        rel.strategies_applied.append(strategy)

        if stream_callback:
            stream_callback(
                f"<thought>Codegen reliability round {round_num}/{max_rounds} "
                f"({strategy})...</thought>\n"
            )

        if diagnostic_hook:
            diagnostic_hook(
                {
                    "type": "codegen_diagnostic",
                    "reliability_round": round_num,
                    "reliability_strategy": strategy,
                    "total_attempts_so_far": rel.total_attempts,
                }
            )

        if patch.get("use_fallback_template"):
            fallback_code = build_runnable_fallback(patched)
            ok, verified = await verify_fallback_executable(
                fallback_code, patched, data_files
            )
            if ok:
                fence = "python" if (state.target_language or "python") == "python" else "html"
                result = CodegenResult(
                    status="fallback_success",
                    code=verified,
                    fenced_code=f"```{fence}\n{verified}\n```",
                    failure_codes=last_result.failure_codes if last_result else [],
                    last_gate="execution",
                    execution_outcome=OUTCOME_OK,
                    regeneration_count=rel.total_attempts,
                    strategies_applied=list(rel.strategies_applied),
                    reliability_round=round_num,
                    total_attempts=rel.total_attempts,
                )
                if diagnostic_hook:
                    diagnostic_hook(
                        {
                            "type": "codegen_result",
                            "codegen_status": "fallback_success",
                            "reliability_round": round_num,
                            "strategies_applied": rel.strategies_applied,
                        }
                    )
                return result

        result = await run_once(
            state=patched,
            max_loops=max_loops,
            stream_callback=stream_callback,
            diagnostic_hook=diagnostic_hook,
            data_files=data_files,
        )
        last_result = result
        rel.record_failure(
            result.failure_codes,
            last_gate=result.last_gate,
            attempts=result.regeneration_count + 1,
        )

        if result.shippable and result.code.strip():
            return _attach_reliability_meta(result, rel)

        if _budget_exhausted(rel):
            break

    # Final fallback after budget or rounds exhausted
    fallback_code = build_runnable_fallback(state)
    ok, verified = await verify_fallback_executable(fallback_code, state, data_files)
    fence = "python" if (state.target_language or "python") == "python" else "html"
    if ok:
        return CodegenResult(
            status="fallback_success",
            code=verified,
            fenced_code=f"```{fence}\n{verified}\n```",
            failure_codes=last_result.failure_codes if last_result else ["RELIABILITY_EXHAUSTED"],
            last_gate="execution",
            execution_outcome=OUTCOME_OK,
            regeneration_count=rel.total_attempts,
            strategies_applied=list(rel.strategies_applied) + ["final_fallback"],
            reliability_round=rel.round,
            total_attempts=rel.total_attempts,
        )

    # Could not produce executable code — return best effort with failure status
    return CodegenResult(
        status="failure",
        code=verified or fallback_code,
        fenced_code=f"```{fence}\n{verified or fallback_code}\n```" if (verified or fallback_code) else "",
        failure_codes=(last_result.failure_codes if last_result else []) or ["RELIABILITY_EXHAUSTED"],
        last_gate=last_result.last_gate if last_result else "",
        execution_outcome=last_result.execution_outcome if last_result else "",
        regeneration_count=rel.total_attempts,
        strategies_applied=list(rel.strategies_applied) + ["final_fallback_failed"],
        reliability_round=rel.round,
        total_attempts=rel.total_attempts,
    )
