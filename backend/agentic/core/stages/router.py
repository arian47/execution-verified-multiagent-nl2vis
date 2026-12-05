"""Router stage: intent classification."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic.core.helpers import build_file_gate, session_core_points
from agentic.core.pipeline_run_options import PipelineContext
from tools.code_artifacts import latest_code_for_stage

if TYPE_CHECKING:
    from agentic.core.pipeline_stage_executor import PipelineStageExecutor


def run_router(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    ctx.recorder = executor.ensure_recorder(ctx)
    ctx.file_gate = build_file_gate(ctx.files)
    executor._emit(
        ctx,
        {
            "status": "Routing request...",
            "agent": executor.pipeline.router.agent_name,
            "file_gate": ctx.file_gate,
        },
    )

    opts = ctx.run_options
    if opts.force_intent:
        intent = opts.force_intent
        ctx.recorder.set_intent(intent)
    else:
        registry = getattr(ctx, "code_artifacts", None) or {}
        has_prior_viz = bool(latest_code_for_stage(registry, "visualization")) or bool(
            (ctx.editor_code or "").strip()
        )
        record_intent = ""
        from tools.database import get_conversation_record

        rec = get_conversation_record(ctx.conversation_id)
        if rec:
            record_intent = str(rec.get("last_intent") or "")
        intent = executor.pipeline.router.run(
            user_request=ctx.user_request,
            files=ctx.files,
            stream_callback=executor._stream(ctx, executor.pipeline.router.agent_name, filter_xml=False),
            conversation_summary=session_core_points(ctx.history),
            has_prior_visualization=has_prior_viz,
            last_intent=record_intent,
        )
        ctx.recorder.set_intent(intent)

    ctx.intent = intent
    ctx.effective_request = (ctx.user_request or "").strip()
    ctx.user_goal_explicit = bool(ctx.effective_request)
    if intent == "visualization" and not ctx.effective_request:
        ctx.effective_request = (
            "Create a clear, informative visualization from the available context."
        )

    executor._emit(
        ctx,
        {
            "type": "telemetry",
            "usage_metadata": getattr(executor.pipeline.router, "last_usage_metadata", {}),
        },
    )
    return executor._maybe_stop(ctx, "router")
