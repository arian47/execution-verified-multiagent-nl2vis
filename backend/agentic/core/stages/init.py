"""Pipeline initialization: file section and environment snapshot."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic.core.pipeline_run_options import PipelineContext

if TYPE_CHECKING:
    from agentic.core.pipeline_stage_executor import PipelineStageExecutor


def run_init(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    if not ctx.intent:
        from agentic.core.stages.router import run_router

        run_router(executor, ctx)

    executor._init_pipeline_context_fields(ctx)
    executor._load_env_snapshot(ctx)
    executor._emit(
        ctx,
        {
            "type": "telemetry",
            "agent": "init",
            "dependency_env": ctx.env_summary,
            "file_gate": ctx.file_gate,
        },
    )
    return executor._maybe_stop(ctx, "init")
