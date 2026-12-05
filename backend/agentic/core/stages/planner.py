"""Planner stage: architecture strategy and fast-path handling."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic.core.config import (
    get_codegen_fastpath_max_request_chars,
    get_codegen_fastpath_viz_codegen,
)
from agentic.core.pipeline_run_options import PipelineContext
from common.text_coerce import coerce_llm_text

if TYPE_CHECKING:
    from agentic.core.pipeline_stage_executor import PipelineStageExecutor


def _ensure_generated_goal(executor: "PipelineStageExecutor", ctx: PipelineContext) -> None:
    if ctx.generated_goal is not None:
        ctx.generated_goal_question = ctx.generated_goal.get("question") or ctx.generated_goal_question
        return
    if ctx.intent == "visualization":
        file_hint = (ctx.file_section or "").strip()
        ctx.generated_goal = {
            "question": (
                (ctx.effective_request or "Create a visualization from the user description.")
                + (("\n\n# Attached files\n" + file_hint[:3000]) if file_hint else "")
            ),
            "visualization": "",
            "rationale": "Direct user request path.",
        }
        ctx.generated_goal_question = ctx.generated_goal.get("question") or ""


def _resolve_viz_fastpath(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    override = ctx.run_options.viz_fastpath_override
    if override is not None:
        return bool(override)
    return (
        get_codegen_fastpath_viz_codegen()
        and ctx.intent == "visualization"
        and not ctx.files
        and len((ctx.user_request or "").strip()) <= get_codegen_fastpath_max_request_chars()
    )


def run_planner(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    _ensure_generated_goal(executor, ctx)
    assert ctx.generated_goal and ctx.generated_goal.get("question")

    planner_status = "Skipping web Retriever; dataset metadata carries context for planning and styling."
    executor._emit(
        ctx,
        {
            "status": planner_status,
            "agent": "system",
        },
    )
    ctx.retriever_examples = []
    executor._emit(
        ctx,
        {
            "type": "telemetry",
            "usage_metadata": {},
            "agent": "system",
            "note": "retriever_disabled",
        },
    )

    ctx.use_viz_fastpath = _resolve_viz_fastpath(executor, ctx)
    if ctx.use_viz_fastpath:
        executor._emit(
            ctx,
            {
                "status": "FastPath: skipping Planner/Stylist for short visualization request",
                "agent": "system",
                "type": "telemetry",
                "viz_fastpath": True,
            },
        )
        ctx.plan = {
            "stylist_instructions": (
                "Clean layout, readable typography, accessible contrast, adequate margins."
            ),
            "codegen_instructions": (
                "Implement one self-contained HTML file with embedded JavaScript that "
                "parses the attached data file by filename when data is present, or uses inline "
                "sample data from context, and renders a single clear visualization with titled axes "
                "and a legend."
            ),
        }
        ctx.styling_instructions = ctx.plan["stylist_instructions"]
        ctx.coding_instructions = ctx.plan["codegen_instructions"]
        ctx.stage_done("stylist")
        executor._emit(
            ctx,
            {
                "type": "telemetry",
                "usage_metadata": {},
                "agent": "system",
                "viz_fastpath": True,
                "skipped_agents": ["planner", "stylist"],
            },
        )
        return executor._maybe_stop(ctx, "planner")

    executor._emit(
        ctx,
        {"status": "Strategizing architecture...", "agent": executor.pipeline.planner.agent_name},
    )
    ctx.plan = executor.pipeline.planner.run(
        user_request=ctx.effective_request,
        generated_goal=ctx.generated_goal_question,
        examples=ctx.retriever_examples,
        files=ctx.file_section,
        provider=ctx.provider,
        model_override=ctx.model_override,
        stream_callback=executor._stream(ctx, executor.pipeline.planner.agent_name),
    )
    ctx.styling_instructions = coerce_llm_text(
        ctx.plan.get("stylist_instructions")
        or "Clean layout, readable typography, accessible contrast, adequate margins."
    )
    ctx.coding_instructions = coerce_llm_text(
        ctx.plan.get("codegen_instructions")
        or (
            "Implement one self-contained HTML file with embedded JavaScript (prefer D3) that "
            "parses the attached data file by filename and renders a single clear visualization "
            "with titled axes and a legend."
        )
    )
    executor._emit(
        ctx,
        {
            "type": "telemetry",
            "usage_metadata": getattr(executor.pipeline.planner, "last_usage_metadata", {}),
        },
    )
    return executor._maybe_stop(ctx, "planner")
