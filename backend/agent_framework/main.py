"""
Main entry point for the Orchestrator-Worker framework.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from agent_framework.agents.base_agent import AgentContext, AgentResult
from agent_framework.agents.orchestrator import OrchestratorAgent
from agent_framework.agents.synthesizer import SynthesizerAgent
from agent_framework.agents.worker_coder import WorkerCoder
from agent_framework.core.state import PipelineState
from agent_framework.quality.failure_trace import last_failed_gate
from agentic.core.config import (
    get_codegen_deliver_partial,
    get_codegen_deliver_until_executable,
    get_codegen_execution_verify,
    get_codegen_orchestrator_decompose,
    resolve_codegen_max_retries,
)

logger = logging.getLogger(__name__)


@dataclass
class CodegenResult:
    """
    Typed outcome of the Orchestrator-Worker pipeline.

    Replaces the previous empty-string-collapses-all-failures contract so distinct
    root causes (truncation vs execution error vs language mismatch vs merge
    conflict) survive to the stage/telemetry boundary. ``fenced_code`` preserves
    the legacy fenced-string return for the adapter (``compat.py``).
    """

    status: str  # "success" | "partial" | "failure" | "fallback_success"
    code: str = ""
    fenced_code: str = ""
    failure_codes: List[str] = field(default_factory=list)
    last_gate: str = ""
    execution_outcome: str = ""
    regeneration_count: int = 0
    merge_report: Dict[str, Any] = field(default_factory=dict)
    reliability_round: int = 0
    total_attempts: int = 0
    strategies_applied: List[str] = field(default_factory=list)

    @property
    def shippable(self) -> bool:
        return self.status in ("success", "fallback_success")


def _select_primary_code(
    merged_contents: Dict[str, str], target_language: str, execution_plan: Any
) -> str:
    """
    Pick the primary deliverable from merged worker outputs.

    Prefers the first planned task's target file, then the conventional default
    (``viz.py``/``index.html``), then any non-empty file — so single-file plans
    behave exactly as before while custom multi-file plans still resolve.
    """
    default = "viz.py" if target_language == "python" else "index.html"
    candidates: List[str] = []
    for task in getattr(execution_plan, "tasks", []) or []:
        files = getattr(task, "target_files", None) or []
        if files:
            candidates.append(files[0])
    candidates.append(default)
    for name in candidates:
        content = merged_contents.get(name, "")
        if content and content.strip():
            return content
    for content in merged_contents.values():
        if content and content.strip():
            return content
    return ""


def _aggregate_quality(
    worker_results: List[AgentResult],
) -> tuple[List[str], str, str, int]:
    """Collapse per-worker quality reports into (failure_codes, last_gate, outcome, attempts)."""
    failure_codes: List[str] = []
    last_gate = ""
    execution_outcome = ""
    attempts = 0
    for r in worker_results:
        qr = r.quality_report or {}
        for fc in qr.get("failure_codes") or []:
            if fc not in failure_codes:
                failure_codes.append(fc)
        try:
            attempts = max(attempts, int(qr.get("attempts") or 0))
        except (TypeError, ValueError):
            pass
        if qr.get("execution_outcome"):
            execution_outcome = str(qr.get("execution_outcome"))
        gate = last_failed_gate(qr)
        if gate:
            last_gate = gate
    return failure_codes, last_gate, execution_outcome, attempts


async def _run_pipeline_once(
    state: PipelineState,
    max_loops: int,
    stream_callback: Optional[Callable[[str], None]] = None,
    diagnostic_hook: Optional[Callable] = None,
    data_files: Optional[List[Dict[str, Any]]] = None,
) -> CodegenResult:
    """
    Single Orchestrator -> Workers -> Synthesizer pass.
    """
    reliability = dict((state.telemetry or {}).get("reliability") or {})
    orchestrator = OrchestratorAgent()
    if stream_callback:
        stream_callback("<thought>Orchestrator decomposing task...</thought>\n")

    if reliability.get("simplify_plan"):
        execution_plan = OrchestratorAgent._single_task_plan(
            state.goal,
            state.plan,
            state.style,
            state.file_section,
            state.target_language,
        )
    elif get_codegen_orchestrator_decompose():
        execution_plan = await orchestrator.generate_plan(
            goal=state.goal,
            plan_context=state.plan,
            style=state.style,
            file_section=state.file_section,
            target_language=state.target_language,
            stream_callback=stream_callback,
        )
    else:
        execution_plan = OrchestratorAgent._single_task_plan(
            state.goal,
            state.plan,
            state.style,
            state.file_section,
            state.target_language,
        )

    worker = WorkerCoder(diagnostic_hook=diagnostic_hook)
    worker_results: List[AgentResult] = []

    merged_data = data_files or list((state.telemetry or {}).get("data_files") or [])
    execution_verify = get_codegen_execution_verify()
    retry_boost = int(reliability.get("retry_boost") or 0)
    base_retries = max_loops - 1 if max_loops > 0 else 0
    worker_retries = resolve_codegen_max_retries(
        base_retries + retry_boost,
        execution_verify=execution_verify,
    )

    contexts: List[tuple[Any, AgentContext]] = []
    initial_files = dict(state.file_contents or {})
    for task in execution_plan.tasks:
        ctx = AgentContext(
            agent_id=task.task_id,
            language=task.language,
            assigned_files=dict(initial_files),
            prompt_overrides={
                "prompt_template": task.prompt_template,
                **{k: str(v) for k, v in task.context_payload.items()},
            },
            telemetry={
                **(state.telemetry or {}),
                "data_files": merged_data,
                "reliability": reliability,
            },
        )
        contexts.append((task, ctx))

    if len(contexts) == 1:
        task, ctx = contexts[0]
        if stream_callback:
            stream_callback(
                f"<thought>Dispatching Worker for task {task.task_id}...</thought>\n"
            )
        worker_results = [
            await worker.generate_code(
                context=ctx,
                max_retries=worker_retries,
                stream_callback=stream_callback,
                data_files=merged_data,
            )
        ]
    else:
        if stream_callback:
            stream_callback(
                f"<thought>Dispatching {len(contexts)} workers in parallel...</thought>\n"
            )
        worker_results = list(
            await asyncio.gather(
                *(
                    worker.generate_code(
                        context=ctx,
                        max_retries=worker_retries,
                        stream_callback=stream_callback,
                        data_files=merged_data,
                    )
                    for _, ctx in contexts
                )
            )
        )

    if stream_callback:
        stream_callback("<thought>Synthesizer merging results...</thought>\n")

    deliver_until = get_codegen_deliver_until_executable()
    synthesizer = SynthesizerAgent(
        deliver_partial=get_codegen_deliver_partial() or deliver_until,
        prefer_shippable_worker=deliver_until,
    )
    merged_contents, report = await synthesizer.synthesize_worker_outputs(
        worker_results=worker_results,
        initial_file_contents=dict(state.file_contents or {}),
        target_language=state.target_language,
    )

    fence = "python" if state.target_language == "python" else "html"
    final_code = _select_primary_code(
        merged_contents, state.target_language, execution_plan
    )

    shippable = any(r.status == "success" for r in worker_results)
    failure_codes, last_gate, execution_outcome, attempts = _aggregate_quality(
        worker_results
    )
    regeneration_count = max(0, attempts - 1)
    merge_report = report.model_dump()
    if diagnostic_hook:
        diagnostic_hook(
            {
                "codegen_not_shippable": not shippable,
                "merge_report": merge_report,
                "quality_reports": [
                    r.quality_report for r in worker_results if r.quality_report
                ],
            }
        )

    def _failure(codes: Optional[List[str]] = None) -> CodegenResult:
        return CodegenResult(
            status="failure",
            code="",
            fenced_code="",
            failure_codes=codes if codes is not None else failure_codes,
            last_gate=last_gate,
            execution_outcome=execution_outcome,
            regeneration_count=regeneration_count,
            merge_report=merge_report,
        )

    if not shippable and not get_codegen_deliver_partial() and not deliver_until:
        return _failure()

    if not final_code.strip():
        return _failure(failure_codes or ["EMPTY_FINAL_CODE"])

    return CodegenResult(
        status="success" if shippable else "partial",
        code=final_code,
        fenced_code=f"```{fence}\n{final_code}\n```",
        failure_codes=failure_codes,
        last_gate=last_gate,
        execution_outcome=execution_outcome,
        regeneration_count=regeneration_count,
        merge_report=merge_report,
    )


async def run_pipeline(
    state: PipelineState,
    max_loops: int,
    stream_callback: Optional[Callable[[str], None]] = None,
    diagnostic_hook: Optional[Callable] = None,
    data_files: Optional[List[Dict[str, Any]]] = None,
) -> CodegenResult:
    """
    Executes the full Orchestrator -> Workers -> Synthesizer pipeline.

    When ``deliver_until_executable`` is enabled, wraps the pass in the outer
    reliability loop until sandbox execution succeeds or a verified fallback runs.
    """
    from agent_framework.quality.reliability_loop import run_pipeline_with_reliability

    return await run_pipeline_with_reliability(
        _run_pipeline_once,
        state=state,
        max_loops=max_loops,
        stream_callback=stream_callback,
        diagnostic_hook=diagnostic_hook,
        data_files=data_files,
    )
