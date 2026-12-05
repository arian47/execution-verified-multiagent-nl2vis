"""Codegen stage: code generation and validation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List

from agent_framework.quality.failure_trace import last_failed_gate
from agentic.core.config import get_codegen_deliver_partial_debug, get_codegen_diagnostics_enabled
from agent_framework.quality.context_budget import synthesize_text_sync
from agentic.core.helpers import build_pipeline_run_summary
from agentic.core.pipeline_run_options import PipelineContext
from agentic.utils.code_output import strip_outer_markdown_code_fence
from common.text_coerce import coerce_llm_text
from tools.code_artifacts import record_artifact
from tools.conversation_store import build_turn_metadata, enrich_model_turn
from tools.database import utc_now_iso

if TYPE_CHECKING:
    from agentic.core.pipeline_stage_executor import PipelineStageExecutor


def run_codegen(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    executor._emit(
        ctx,
        {"status": "Writing & Validating code via Pipeline...", "agent": "worker_coder"},
    )

    if ctx.use_viz_fastpath:
        ctx.style = {
            "styling_guide": "Readable axis labels, balanced whitespace, WCAG-friendly colors."
        }

    codegen_styling_guide = coerce_llm_text(
        ctx.style.get("styling_guide")
        or "Readable axis labels, balanced whitespace, WCAG-friendly colors."
    )
    compact_goal = synthesize_text_sync(
        ctx.generated_goal_question,
        purpose="codegen stage: goal",
        target_chars=2200,
    )
    compact_plan = synthesize_text_sync(
        ctx.coding_instructions,
        purpose="codegen stage: plan",
        target_chars=1400,
    )
    compact_style = synthesize_text_sync(
        codegen_styling_guide,
        purpose="codegen stage: style",
        target_chars=1200,
    )
    compact_file_section = synthesize_text_sync(
        ctx.file_section or "",
        purpose="codegen stage: file section",
        target_chars=3500,
    )

    initial_code = ""
    if ctx.run_mode == "edit_visualization" and ctx.edit_base_code:
        initial_code = ctx.edit_base_code
        edit_prefix = (
            f"Apply user edit to existing visualization code: {ctx.edit_instruction}. "
            "Preserve data loading and chart logic unless the user asks to change them.\n\n"
        )
        compact_goal = edit_prefix + compact_goal

    latest_dependency_diag: Dict[str, Any] = {}
    latest_codegen_failure_codes: List[str] = []
    latest_codegen_trace: Dict[str, Any] = {}
    latest_codegen_result: Dict[str, Any] = {}
    diagnostics_enabled = get_codegen_diagnostics_enabled() or (
        ctx.path == "GUI" and get_codegen_deliver_partial_debug()
    )

    codegen_loop_limit = ctx.codegen_loop_limit
    if ctx.files:
        codegen_loop_limit = max(codegen_loop_limit, 5)

    def codegen_diagnostic_hook(payload):
        nonlocal latest_dependency_diag, latest_codegen_failure_codes, latest_codegen_trace
        nonlocal latest_codegen_result
        if isinstance(payload, dict) and payload.get("dependency_profile_final"):
            latest_dependency_diag = payload.get("dependency_profile_final") or {}
        if isinstance(payload, dict) and payload.get("dependency_diagnostic"):
            latest_dependency_diag = payload.get("dependency_diagnostic") or latest_dependency_diag
        if isinstance(payload, dict) and payload.get("failure_codes"):
            latest_codegen_failure_codes = list(payload.get("failure_codes") or [])
        if isinstance(payload, dict) and payload.get("type") == "codegen_result":
            latest_codegen_result = payload
        if isinstance(payload, dict) and payload.get("type") == "codegen_failure_trace":
            latest_codegen_trace = payload
            if not latest_codegen_trace.get("_recorded"):
                rec = executor.ensure_recorder(ctx)
                rec.append_ndjson({**payload, "_recorded": True})
        if diagnostics_enabled and isinstance(payload, dict):
            if payload.get("type") == "codegen_failure_trace":
                return
            out = {"type": "codegen_diagnostic", **payload}
            executor._emit(ctx, out)

    ctx.current_code = executor.pipeline.codegen_pipeline.run(
        goal=compact_goal,
        plan=compact_plan,
        style=compact_style,
        file_section=compact_file_section,
        env_versions=ctx.env_snapshot,
        max_loops=codegen_loop_limit,
        stream_callback=executor._stream(ctx, "worker_coder"),
        diagnostic_hook=codegen_diagnostic_hook,
        files=ctx.files,
        initial_code=initial_code,
    )
    ctx.current_code = strip_outer_markdown_code_fence(ctx.current_code)
    codegen_status = str(latest_codegen_result.get("codegen_status") or "")
    if codegen_status:
        codegen_ok = codegen_status in ("success", "fallback_success")
    else:
        codegen_ok = bool((ctx.current_code or "").strip())

    if isinstance(latest_dependency_diag, dict) and latest_dependency_diag:
        pass  # dependency diagnostics retained in trace

    regeneration_count = int(latest_codegen_result.get("regeneration_count") or 0)

    if codegen_ok:
        executor._emit(ctx, {"status": "Code generation complete!", "agent": "worker_coder"})
        if ctx.current_code.strip():
            record_artifact(
                ctx,
                "visualization",
                ctx.current_code,
                source="pipeline",
                language=ctx.editor_language,
            )
        success_diag = {
            "type": "codegen_diagnostic",
            "codegen_succeeded": True,
            "shippable": True,
            "regeneration_count": regeneration_count,
            "first_pass": regeneration_count == 0,
        }
        if latest_codegen_result.get("reliability_round"):
            success_diag["reliability_round"] = latest_codegen_result["reliability_round"]
        if latest_codegen_result.get("total_attempts"):
            success_diag["total_attempts"] = latest_codegen_result["total_attempts"]
        if latest_codegen_result.get("strategies_applied"):
            success_diag["strategies_applied"] = latest_codegen_result["strategies_applied"]
        if latest_codegen_result.get("execution_outcome"):
            success_diag["execution_outcome"] = latest_codegen_result["execution_outcome"]
        executor._emit(ctx, success_diag)
        rec = executor.ensure_recorder(ctx)
        rec.append_ndjson(success_diag)
    else:
        fail_payload = {
            "status": "Codegen did not produce shippable code.",
            "agent": "worker_coder",
            "codegen_failed": True,
            "reason": "not_shippable",
        }
        if latest_codegen_failure_codes:
            fail_payload["failure_codes"] = latest_codegen_failure_codes
        if latest_codegen_trace:
            fail_payload["last_gate"] = latest_codegen_trace.get("last_gate") or ""
            fail_payload["execution_outcome"] = latest_codegen_trace.get(
                "execution_outcome"
            ) or ""
        elif latest_codegen_result:
            fail_payload["last_gate"] = latest_codegen_result.get("last_gate") or ""
            fail_payload["execution_outcome"] = (
                latest_codegen_result.get("execution_outcome") or ""
            )
            if not latest_codegen_failure_codes and latest_codegen_result.get(
                "failure_codes"
            ):
                fail_payload["failure_codes"] = list(
                    latest_codegen_result.get("failure_codes") or []
                )
        elif latest_codegen_failure_codes:
            fail_payload["last_gate"] = last_failed_gate(
                {"gate_results": [], "failure_codes": latest_codegen_failure_codes}
            )
        executor._emit(ctx, fail_payload)
        rec = executor.ensure_recorder(ctx)
        rec.append_ndjson({"type": "codegen_diagnostic", **fail_payload})
        if not latest_codegen_trace and get_codegen_deliver_partial_debug():
            rec.append_ndjson(
                {
                    "type": "codegen_failure_trace",
                    "shippable": False,
                    "failure_codes": latest_codegen_failure_codes,
                    "last_codegen_attempt": {
                        "target_file": "viz.py",
                        "code": "",
                        "truncated": False,
                        "code_length": 0,
                    },
                    "note": "no_worker_trace_received",
                }
            )

    if ctx.current_code:
        complete_stub = {
            "status": "complete",
            "intent": ctx.intent,
            "response_text": ctx.current_code,
            "code": ctx.current_code,
        }
        meta = build_turn_metadata(ctx, status="complete", complete_payload=complete_stub)
        model_turn = {
            "role": "model",
            "parts": [{"text": ctx.current_code}],
            "pipeline_run_id": ctx.recorder.run_id if ctx.recorder else None,
            "ts": utc_now_iso(),
            "metadata": meta,
        }
        enrich_model_turn(
            model_turn,
            metadata=meta,
            run_id=ctx.recorder.run_id if ctx.recorder else None,
        )
        ctx.history.append(model_turn)

    pipeline_summary = build_pipeline_run_summary(ctx)
    executor._emit(
        ctx,
        {
            "type": "telemetry",
            "agent": "system",
            "pipeline_summary": pipeline_summary,
        },
    )

    complete_payload: Dict[str, Any] = {
        "status": "complete",
        "conversation_id": ctx.conversation_id,
        "intent": ctx.intent,
        "response_text": ctx.current_code,
        "pipeline_summary": pipeline_summary,
        "session_core_points": ctx.session_points,
        "usage_metadata": {"total_token_count": 0},
        "viz_fastpath": bool(ctx.use_viz_fastpath),
        "codegen_status": codegen_status or ("success" if codegen_ok else "failure"),
        "regeneration_count": regeneration_count,
    }
    if latest_codegen_result.get("reliability_round"):
        complete_payload["reliability_round"] = latest_codegen_result["reliability_round"]
    if latest_codegen_result.get("total_attempts"):
        complete_payload["total_attempts"] = latest_codegen_result["total_attempts"]
    if latest_codegen_result.get("strategies_applied"):
        complete_payload["strategies_applied"] = latest_codegen_result["strategies_applied"]
    if ctx.recorder:
        complete_payload["pipeline_run_id"] = ctx.recorder.run_id
    if not codegen_ok:
        complete_payload["codegen_failed"] = True
        complete_payload["failure_codes"] = (
            latest_codegen_trace.get("failure_codes")
            or latest_codegen_failure_codes
            or []
        )
        complete_payload["last_gate"] = (
            latest_codegen_trace.get("last_gate")
            or last_failed_gate(latest_codegen_trace.get("quality_report"))
            or ""
        )
        if latest_codegen_trace.get("execution_outcome"):
            complete_payload["execution_outcome"] = latest_codegen_trace[
                "execution_outcome"
            ]
    executor._emit(ctx, complete_payload)
    ctx.stage_done("codegen")
    return executor._maybe_stop(ctx, "codegen")
