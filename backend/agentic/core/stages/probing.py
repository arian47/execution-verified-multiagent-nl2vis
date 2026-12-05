"""Dataset probing stage."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic.core.config import get_metadata_probe_max_codegen_loops, use_custom_dataset_grounding
from agentic.core.helpers import build_pipeline_run_summary
from agentic.core.pipeline_run_options import PipelineContext
from tools.code_artifacts import record_artifact

if TYPE_CHECKING:
    from agentic.core.pipeline_stage_executor import PipelineStageExecutor


def run_probing(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    if ctx.intent not in ("dataset_with_goal", "dataset_explore"):
        ctx.stage_done("probing")
        return False

    if use_custom_dataset_grounding(ctx.intent or ""):
        executor._emit(
            ctx,
            {
                "status": "Running custom metadata probing...",
                "agent": executor.pipeline.custom_data_probing.agent_name,
            },
        )
        probe_agent = executor.pipeline.custom_data_probing.agent_name

        def probe_on_status(msg: str, *, agent: str = probe_agent) -> None:
            executor._emit(ctx, {"status": msg, "agent": agent})

        probe_stream = executor._stream(ctx, probe_agent)
        codegen_stream = executor._stream(ctx, "worker_coder")

        def combined_stream(chunk: str) -> None:
            probe_stream(chunk)

        ctx.probe_output = executor.pipeline.custom_data_probing.run(
            files=ctx.files,
            user_request=ctx.effective_request,
            intent=ctx.intent,
            n_samples=ctx.summarizer_n_samples,
            summary_method=ctx.summarizer_summary_method,
            provider=ctx.provider,
            model_override=ctx.model_override,
            stream_callback=combined_stream,
            codegen_stream_callback=codegen_stream,
            on_status=probe_on_status,
            file_section=ctx.file_section,
            max_codegen_loops=min(
                ctx.codegen_loop_limit, get_metadata_probe_max_codegen_loops()
            ),
        )
        probing = (ctx.probe_output or {}).get("probing") if isinstance(ctx.probe_output, dict) else {}
        executor._emit(
            ctx,
            {
                "type": "telemetry",
                "agent": probe_agent,
                "probe_output": {
                    "probing": {
                        "interpreted_visualization_goal": (probing or {}).get(
                            "interpreted_visualization_goal"
                        ),
                        "goal_confidence": (probing or {}).get("goal_confidence"),
                        "goal_reasoning": (probing or {}).get("goal_reasoning"),
                        "extraction_code": str((probing or {}).get("extraction_code") or "")[:8000],
                        "skipped": (probing or {}).get("skipped"),
                        "error": (probing or {}).get("error"),
                    },
                },
                "metadata_path": "custom_probing",
                "pipeline_summary": build_pipeline_run_summary(ctx),
            },
        )
        extraction_code = str((probing or {}).get("extraction_code") or "").strip()
        if extraction_code:
            record_artifact(ctx, "probing", extraction_code, source="pipeline", language="python")
        return executor._maybe_stop(ctx, "probing")

    executor._emit(
        ctx,
        {
            "status": "Summarizing dataset (LIDA)...",
            "agent": executor.pipeline.data_summarizer.agent_name,
        },
    )
    ctx.data_summary = executor.pipeline.data_summarizer.run(
        files=ctx.files,
        n_samples=ctx.summarizer_n_samples,
        summary_method=ctx.summarizer_summary_method,
        provider=ctx.provider,
        model_override=ctx.model_override,
        stream_callback=executor._stream(ctx, executor.pipeline.data_summarizer.agent_name),
    )
    ctx.probe_output = {"probing": {"metadata_path": "lida_summarizer"}}
    executor._emit(
        ctx,
        {
            "type": "telemetry",
            "usage_metadata": getattr(
                executor.pipeline.data_summarizer, "last_usage_metadata", {}
            ),
            "data_summary": {
                "num_columns": ctx.data_summary.get("num_columns", 0),
                "num_rows": ctx.data_summary.get("num_rows", 0),
                "field_names": ctx.data_summary.get("field_names", []),
            },
            "metadata_path": "lida_summarizer",
            "pipeline_summary": build_pipeline_run_summary(ctx),
        },
    )
    return executor._maybe_stop(ctx, "probing")
