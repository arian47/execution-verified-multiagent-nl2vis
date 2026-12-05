"""Chat intent stage."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic.core.helpers import build_pipeline_run_summary, compact_codegen_text
from agentic.core.pipeline_run_options import PipelineContext
from tools.code_artifacts import latest_code_for_stage, record_artifact
from tools.conversation_store import build_turn_metadata
from tools.database import utc_now_iso

if TYPE_CHECKING:
    from agentic.core.pipeline_stage_executor import PipelineStageExecutor


def run_chat(executor: "PipelineStageExecutor", ctx: PipelineContext) -> bool:
    if ctx.intent != "chat":
        ctx.stage_done("chat")
        return False

    executor._emit(
        ctx,
        {"status": "Generating response...", "agent": executor.pipeline.chat_agent.agent_name},
    )
    file_section = ctx.file_section
    viz_code = latest_code_for_stage(ctx.code_artifacts or {}, "visualization")
    if not viz_code.strip() and (ctx.editor_code or "").strip():
        viz_code = ctx.editor_code
    if viz_code.strip():
        snippet = compact_codegen_text(viz_code, max_chars=1200)
        file_section = (file_section or "").strip()
        viz_block = (
            "Current visualization code from this session (for context):\n"
            f"{snippet}\n"
        )
        file_section = f"{file_section}\n\n{viz_block}".strip() if file_section else viz_block

    ctx.chat_result = executor.pipeline.chat_agent.run(
        user_request=(ctx.user_request or "").strip(),
        files=file_section,
        history=ctx.history,
        provider=ctx.provider,
        model_override=ctx.model_override,
        stream_callback=executor._stream(ctx, executor.pipeline.chat_agent.agent_name),
    )

    chat_response = ctx.chat_result.get("response", "")
    chat_code = ctx.chat_result.get("code")
    if isinstance(chat_code, str) and chat_code.strip():
        record_artifact(ctx, "chat", chat_code.strip(), source="pipeline")

    executor._emit(
        ctx,
        {
            "type": "telemetry",
            "usage_metadata": getattr(executor.pipeline.chat_agent, "last_usage_metadata", {}),
        },
    )

    complete_payload = {
        "status": "complete",
        "conversation_id": ctx.conversation_id,
        "intent": ctx.intent,
        "response_text": chat_response,
        "code": chat_code,
        "programming_languages": ctx.chat_result.get("programming_languages"),
    }
    meta = build_turn_metadata(ctx, status="complete", complete_payload=complete_payload)
    model_turn = {
        "role": "model",
        "parts": [{"text": chat_response}],
        "pipeline_run_id": ctx.recorder.run_id if ctx.recorder else None,
        "ts": utc_now_iso(),
        "metadata": meta,
    }
    ctx.history.append(model_turn)

    pipeline_summary = build_pipeline_run_summary(ctx)

    executor._emit(
        ctx,
        {
            **complete_payload,
            "session_core_points": ctx.session_points,
            "usage_metadata": {"total_token_count": 0},
            "pipeline_summary": pipeline_summary,
        },
    )
    ctx.stage_done("chat")
    return True
