"""Synchronous stage-by-stage pipeline execution."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic.core.code_edit_classifier import apply_classification_to_context, classify_code_edit
from agentic.core.config import use_custom_dataset_grounding
from agentic.core.helpers import stages_for_intent
from agentic.core.helpers.files import resolve_conversation_files
from agentic.core.pipeline_run_options import PipelineContext
from agentic.core.stages import (
    run_chat,
    run_codegen,
    run_init,
    run_metadata,
    run_planner,
    run_probing,
    run_router,
    run_stylist,
)
from agentic.core.stages.base import StageSupport
from agentic.core.stages.planner import _ensure_generated_goal
from tools.code_artifacts import restore_edit_context_from_snapshot
from tools.conversation_store import load_conversation_snapshot
from tools.database import get_conversation_record

if TYPE_CHECKING:
    from agentic.core.main_orchestrator import AgentPipeline


class PipelineStageExecutor(StageSupport):
    """Runs individual pipeline stages against shared PipelineContext."""

    def __init__(self, pipeline: "AgentPipeline") -> None:
        self.pipeline = pipeline

    def _prepare_run_context(self, ctx: PipelineContext) -> None:
        snapshot = load_conversation_snapshot(ctx.conversation_id)
        if isinstance(snapshot.get("code_artifacts"), dict):
            ctx.code_artifacts = dict(snapshot.get("code_artifacts") or {})
        ctx.files = resolve_conversation_files(ctx.files, ctx.history)
        record = get_conversation_record(ctx.conversation_id)
        last_intent = str((record or {}).get("last_intent") or snapshot.get("intent") or "")
        classification = classify_code_edit(
            ctx.user_request,
            code_artifacts=ctx.code_artifacts,
            files=ctx.files,
            editor_code=ctx.editor_code,
            editor_artifact_stage=ctx.editor_artifact_stage,
            last_intent=last_intent,
        )
        apply_classification_to_context(ctx, classification)
        ctx._edit_classification = classification  # noqa: SLF001 — debug/telemetry
        if ctx.run_mode != "new_run":
            restore_edit_context_from_snapshot(ctx, snapshot)
            if ctx.recorder:
                ctx.recorder.append_ndjson(
                    {
                        "type": "edit_classification",
                        "run_mode": ctx.run_mode,
                        "target_stage": ctx.edit_target_stage,
                        "confidence": classification.get("confidence"),
                        "reason": classification.get("reason"),
                        "edit_base_source": classification.get("edit_base_source"),
                    }
                )

    def run_stage(self, ctx: PipelineContext, stage: str) -> bool:
        """Run one stage. Returns True if pipeline should stop (stop_after or terminal)."""
        handlers = {
            "router": self.run_router,
            "init": self.run_init,
            "chat": self.run_chat,
            "probing": self.run_probing,
            "metadata": self.run_metadata,
            "planner": self.run_planner,
            "stylist": self.run_stylist,
            "codegen": self.run_codegen,
        }
        handler = handlers.get(stage)
        if handler is None:
            raise ValueError(f"Unknown stage: {stage}")
        if ctx.is_stage_complete(stage):
            return False
        return handler(ctx)

    def run_until_complete(self, ctx: PipelineContext) -> None:
        self.ensure_recorder(ctx)
        self._prepare_run_context(ctx)

        if ctx.run_mode == "edit_visualization":
            self._run_edit_visualization(ctx)
            return
        if ctx.run_mode == "edit_probing":
            self._run_edit_probing(ctx)
            return
        if ctx.run_mode == "chat_followup":
            self._run_chat_followup(ctx)
            return

        if not ctx.intent:
            self.run_router(ctx)
        intent = ctx.intent or "visualization"
        for stage in stages_for_intent(intent):
            if ctx.is_stage_complete(stage):
                continue
            stopped = self.run_stage(ctx, stage)
            if stopped:
                return
            if stage == "chat":
                return

    def _run_chat_followup(self, ctx: PipelineContext) -> None:
        ctx.intent = "chat"
        ctx.run_options.force_intent = "chat"
        if ctx.recorder:
            ctx.recorder.set_intent("chat")
        self._emit(
            ctx,
            {
                "status": "Continuing conversation about prior visualization...",
                "agent": "system",
                "run_mode": ctx.run_mode,
            },
        )
        for stage in stages_for_intent("chat"):
            if ctx.is_stage_complete(stage):
                continue
            stopped = self.run_stage(ctx, stage)
            if stopped:
                return

    def _run_edit_probing(self, ctx: PipelineContext) -> None:
        snapshot = load_conversation_snapshot(ctx.conversation_id)
        if not ctx.intent:
            edit_ctx = snapshot.get("edit_context") if isinstance(snapshot, dict) else {}
            ctx.intent = str((edit_ctx or {}).get("intent") or "dataset_with_goal")
        intent = ctx.intent or "dataset_with_goal"
        ctx.files = resolve_conversation_files(ctx.files, ctx.history)

        if not use_custom_dataset_grounding(intent):
            ctx.stage_done("probing")
            ctx.stage_done("metadata")
            self._emit(
                ctx,
                {
                    "status": "Probing script edits require custom probing (not used on LIDA explore path).",
                    "agent": "system",
                    "run_mode": ctx.run_mode,
                },
            )
            return

        if ctx.recorder:
            ctx.recorder.set_intent(intent)
        self._emit(
            ctx,
            {
                "status": "Re-running custom probing after script edit request...",
                "agent": "system",
                "run_mode": ctx.run_mode,
            },
        )
        self._init_pipeline_context_fields(ctx)
        ctx.effective_request = (ctx.edit_instruction or ctx.user_request or "").strip()
        ctx.user_goal_explicit = bool(ctx.effective_request)

        for stage in ("probing", "metadata", "planner", "stylist", "codegen"):
            stopped = self.run_stage(ctx, stage)
            if stopped:
                return

    def _run_edit_visualization(self, ctx: PipelineContext) -> None:
        self._init_pipeline_context_fields(ctx)
        ctx.effective_request = (ctx.user_request or "").strip() or ctx.effective_request
        if not ctx.intent:
            snapshot = load_conversation_snapshot(ctx.conversation_id)
            edit_ctx = snapshot.get("edit_context") if isinstance(snapshot, dict) else {}
            ctx.intent = str((edit_ctx or {}).get("intent") or "visualization")
        if ctx.recorder:
            ctx.recorder.set_intent(ctx.intent or "visualization")
        self._emit(
            ctx,
            {
                "status": "Applying visualization edit (fast path)...",
                "agent": "system",
                "run_mode": ctx.run_mode,
            },
        )
        self._load_env_snapshot(ctx)
        self._ensure_generated_goal(ctx)
        self.run_codegen(ctx)

    def run_router(self, ctx: PipelineContext) -> bool:
        return run_router(self, ctx)

    def run_init(self, ctx: PipelineContext) -> bool:
        return run_init(self, ctx)

    def run_chat(self, ctx: PipelineContext) -> bool:
        return run_chat(self, ctx)

    def run_probing(self, ctx: PipelineContext) -> bool:
        return run_probing(self, ctx)

    def run_metadata(self, ctx: PipelineContext) -> bool:
        return run_metadata(self, ctx)

    def run_planner(self, ctx: PipelineContext) -> bool:
        return run_planner(self, ctx)

    def run_stylist(self, ctx: PipelineContext) -> bool:
        return run_stylist(self, ctx)

    def run_codegen(self, ctx: PipelineContext) -> bool:
        return run_codegen(self, ctx)

    def _ensure_generated_goal(self, ctx: PipelineContext) -> None:
        _ensure_generated_goal(self, ctx)
