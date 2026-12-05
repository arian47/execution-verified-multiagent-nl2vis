"""Shared stage support helpers for PipelineStageExecutor."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

from agentic.core.env_snapshot import compact_env_summary, get_env_compat_snapshot
from agentic.core.pipeline_run_options import PipelineContext
from pipeline_runs.recorder import RunRecorder

if TYPE_CHECKING:
    from agentic.core.main_orchestrator import AgentPipeline


class StageSupport:
    """Mixin providing shared emit/stream/context helpers for pipeline stages."""

    pipeline: "AgentPipeline"

    def ensure_recorder(self, ctx: PipelineContext) -> RunRecorder:
        if ctx.recorder is None:
            run_path = ctx.path if ctx.path in ("GUI", "MANUAL") else "MANUAL"
            ctx.recorder = RunRecorder.start(
                run_id=str(uuid.uuid4()),
                conversation_id=ctx.conversation_id,
                user_request=ctx.user_request,
                files=ctx.files,
                path=run_path,
            )
        return ctx.recorder

    def _emit(self, ctx: PipelineContext, payload: Dict[str, Any]) -> None:
        if ctx.send_update:
            ctx.send_update(payload)

    def _stream(self, ctx: PipelineContext, agent: str, *, filter_xml: bool = False):
        if ctx.make_stream_callback:
            return ctx.make_stream_callback(agent, filter_xml=filter_xml)
        return None

    def _maybe_stop(self, ctx: PipelineContext, stage: str) -> bool:
        ctx.stage_done(stage)
        stop = ctx.run_options.stop_after
        if stop and stop == stage:
            self._emit(
                ctx,
                {
                    "status": "stage_complete",
                    "stage": stage,
                    "run_id": ctx.recorder.run_id if ctx.recorder else None,
                    "conversation_id": ctx.conversation_id,
                    "intent": ctx.intent,
                    "partial": {
                        "generated_goal": ctx.generated_goal,
                        "data_summary": ctx.data_summary,
                        "current_code": ctx.current_code,
                    },
                },
            )
            return True
        return False

    def _init_pipeline_context_fields(self, ctx: PipelineContext) -> None:
        from agentic.core.helpers import build_file_section, session_core_points

        ctx.session_points = session_core_points(ctx.history)
        ctx.file_section = build_file_section(ctx.files)

    def _load_env_snapshot(self, ctx: PipelineContext) -> None:
        repo_root = Path(__file__).resolve().parents[4]
        ctx.env_snapshot = get_env_compat_snapshot(repo_root=repo_root)
        ctx.env_summary = compact_env_summary(ctx.env_snapshot)
