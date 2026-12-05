"""Stylist stage: visual style definition."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic.core.pipeline_run_options import PipelineContext

if TYPE_CHECKING:
    from agentic.core.pipeline_stage_executor import PipelineStageExecutor


def run_stylist(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    if ctx.use_viz_fastpath or ctx.is_stage_complete("stylist"):
        ctx.stage_done("stylist")
        return executor._maybe_stop(ctx, "stylist")

    executor._emit(
        ctx,
        {"status": "Defining visual styles...", "agent": executor.pipeline.stylist.agent_name},
    )
    ctx.style = executor.pipeline.stylist.run(
        goal=ctx.generated_goal_question or "",
        plan=ctx.styling_instructions,
        retriever_examples=ctx.retriever_examples,
        provider=ctx.provider,
        model_override=ctx.model_override,
        stream_callback=executor._stream(ctx, executor.pipeline.stylist.agent_name),
    )
    executor._emit(
        ctx,
        {
            "type": "telemetry",
            "usage_metadata": getattr(executor.pipeline.stylist, "last_usage_metadata", {}),
        },
    )
    return executor._maybe_stop(ctx, "stylist")
