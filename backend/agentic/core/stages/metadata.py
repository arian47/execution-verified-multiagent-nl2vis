"""Metadata extraction and goal generation stage."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic.core.config import use_custom_dataset_grounding
from agentic.core.helpers import (
    build_pipeline_run_summary,
    lida_pipeline_goal_question,
)
from agentic.core.pipeline_run_options import PipelineContext
from tools.code_artifacts import record_artifact

if TYPE_CHECKING:
    from agentic.core.pipeline_stage_executor import PipelineStageExecutor


def _run_lida_metadata(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    executor._emit(
        ctx,
        {
            "status": "Generating visualization goal (LIDA path)...",
            "agent": executor.pipeline.goal_generator.agent_name,
        },
    )
    data_summary = ctx.data_summary or {}
    goals = executor.pipeline.goal_generator.run(
        data_summary=data_summary,
        n=1,
        user_request=ctx.effective_request,
        provider=ctx.provider,
        model_override=ctx.model_override,
        stream_callback=executor._stream(ctx, executor.pipeline.goal_generator.agent_name),
    )
    if goals:
        goal = goals[0]
    elif ctx.intent == "dataset_with_goal":
        goal = {
            "index": 0,
            "question": ctx.effective_request,
            "visualization": ctx.effective_request,
            "rationale": "User-stated visualization goal.",
        }
    else:
        goal = {
            "index": 0,
            "question": "Explore the dataset with an informative visualization.",
            "visualization": "Suggest an appropriate chart for the dataset columns.",
            "rationale": "Fallback goal when GoalGenerator returned no goals.",
        }

    goal_text = lida_pipeline_goal_question(
        data_summary=data_summary,
        goal=goal,
        intent=ctx.intent or "",
        user_request=ctx.effective_request,
    )
    ctx.generated_goal = {
        "question": goal_text,
        "visualization": goal.get("visualization") or "",
        "rationale": goal.get("rationale") or "LIDA summarizer + goal generator path.",
    }
    ctx.generated_goal_question = goal_text

    executor._emit(
        ctx,
        {
            "type": "telemetry",
            "usage_metadata": getattr(
                executor.pipeline.goal_generator, "last_usage_metadata", {}
            ),
            "metadata_path": "lida_summarizer",
            "generated_goal": ctx.generated_goal,
            "pipeline_summary": build_pipeline_run_summary(ctx),
        },
    )
    executor._emit(
        ctx,
        {
            "status": "Using LIDA summarizer metadata for visualization pipeline.",
            "agent": "system",
            "generated_goal": ctx.generated_goal,
        },
    )
    return executor._maybe_stop(ctx, "metadata")


def _run_custom_metadata(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    executor._emit(
        ctx,
        {
            "status": "Extracting metadata from probing code...",
            "agent": executor.pipeline.metadata_extractor.agent_name,
        },
    )
    probe_output = ctx.probe_output or {}
    probing_code = probe_output.get("probing", {}).get("extraction_code", "") if isinstance(probe_output, dict) else ""
    ctx.data_summary = executor.pipeline.metadata_extractor.run(
        files=ctx.files,
        probing_code=probing_code,
        probe_output=probe_output,
        user_request=ctx.effective_request,
        provider=ctx.provider,
        model_override=ctx.model_override,
        stream_callback=executor._stream(ctx, executor.pipeline.metadata_extractor.agent_name),
    )
    if isinstance(probe_output, dict):
        ctx.data_summary["probing"] = probe_output.get("probing")

    probing_block = probe_output.get("probing") if isinstance(probe_output, dict) else {}
    interpreted = (probing_block or {}).get("interpreted_visualization_goal")
    goal_reasoning = (probing_block or {}).get("goal_reasoning")
    generated_viz = interpreted or ""
    generated_rationale = str(goal_reasoning or "").strip()

    skip_goal_generator = ctx.intent == "dataset_with_goal" and (
        bool(getattr(ctx, "user_goal_explicit", False))
        or bool((ctx.effective_request or "").strip())
    )

    if skip_goal_generator:
        generated_viz = str(interpreted or ctx.effective_request or generated_viz or "").strip()
        if not generated_rationale:
            generated_rationale = "User-stated visualization goal with custom metadata extraction."
        goal_text = lida_pipeline_goal_question(
            data_summary=ctx.data_summary,
            goal={
                "question": ctx.effective_request or generated_viz,
                "visualization": generated_viz,
                "rationale": generated_rationale,
            },
            intent=ctx.intent or "",
            user_request=ctx.effective_request,
        )
    else:
        goals = executor.pipeline.goal_generator.run(
            data_summary=ctx.data_summary,
            n=1,
            user_request=ctx.effective_request,
            provider=ctx.provider,
            model_override=ctx.model_override,
            stream_callback=executor._stream(ctx, executor.pipeline.goal_generator.agent_name),
        )
        if goals:
            gen_goal = goals[0]
            generated_viz = str(gen_goal.get("visualization") or generated_viz or "").strip()
            generated_rationale = str(gen_goal.get("rationale") or generated_rationale or "").strip()
            goal_text = lida_pipeline_goal_question(
                data_summary=ctx.data_summary,
                goal=gen_goal,
                intent=ctx.intent or "",
                user_request=ctx.effective_request,
            )
        else:
            goal_text = lida_pipeline_goal_question(
                data_summary=ctx.data_summary,
                goal={
                    "question": ctx.effective_request or generated_viz,
                    "visualization": generated_viz,
                    "rationale": generated_rationale,
                },
                intent=ctx.intent or "",
                user_request=ctx.effective_request,
            )

    ctx.generated_goal = {
        "question": goal_text,
        "visualization": generated_viz,
        "rationale": generated_rationale,
    }
    ctx.generated_goal_question = goal_text

    executor._emit(
        ctx,
        {
            "type": "telemetry",
            "usage_metadata": getattr(
                executor.pipeline.metadata_extractor, "last_usage_metadata", {}
            ),
            "data_summary": {
                "file_name": ctx.data_summary.get("file_name"),
                "num_columns": ctx.data_summary.get("num_columns", 0),
                "num_rows": ctx.data_summary.get("num_rows", 0),
                "field_names": ctx.data_summary.get("field_names", []),
                "reasoning": str(ctx.data_summary.get("reasoning") or "")[:600],
            },
            "metadata_path": "custom_probing",
            "generated_goal": ctx.generated_goal,
            "pipeline_summary": build_pipeline_run_summary(ctx),
        },
    )
    if probing_code.strip():
        record_artifact(ctx, "metadata", probing_code, source="pipeline", language="python")
    return executor._maybe_stop(ctx, "metadata")


def run_metadata(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    if ctx.intent not in ("dataset_with_goal", "dataset_explore"):
        ctx.stage_done("metadata")
        return False

    if use_custom_dataset_grounding(ctx.intent or ""):
        return _run_custom_metadata(executor, ctx)
    return _run_lida_metadata(executor, ctx)
