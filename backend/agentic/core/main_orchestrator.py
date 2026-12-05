"""
Agent Pipeline Module

Orchestrates the multi-agent workflow for generating data visualizations.

Pipeline flows (companion pipeline):
    chat:
        router → init → chat

    visualization:
        router → init → planner → stylist → codegen

    dataset_with_goal / dataset_explore:
        router → init → probing → metadata → planner → stylist → codegen

Default dataset grounding is intent-based: ``dataset_with_goal`` uses
CustomDataProbingAgent + MetadataExtractionAgent; ``dataset_explore`` uses
LIDA (DataSummarizer + GoalGenerator). Set ``pipeline.use_custom_probing_agent: true``
to use custom probing on explore as well.
"""
import json
import asyncio
import logging
import threading
import traceback
import uuid
from typing import AsyncGenerator, Dict, Any, List, Optional

from agentic.core.pipeline_run_options import PipelineContext, PipelineRunOptions
from agentic.core.pipeline_stage_executor import PipelineStageExecutor
from agentic.core.router import RouterAgent
from agentic.agents.planner import PlannerAgent
from agentic.agents.stylist import StylistAgent
from agentic.agents.chat import ChatAgent
from agentic.agents.data_summarizer import DataSummarizerAgent
from agentic.agents.goal_generator import GoalGeneratorAgent
from agentic.agents.metadata_extraction import MetadataExtractionAgent
from agent_framework.compat import create_codegen_pipeline
from pipeline_runs.recorder import RunRecorder
from agentic.agents.custom_data_probing import CustomDataProbingAgent
from tools.conversation_store import (
    persist_conversation_after_run,
    persist_conversation_at_run_start,
)

logger = logging.getLogger(__name__)


class AgentPipeline:
    """
    Orchestrates the multi-agent workflow for data visualization generation.

    The pipeline manages:
        - Agent instantiation and configuration
        - Execution flow control with 4 routing paths
        - LIDA or custom probing + metadata extraction on dataset paths
        - Iteration limits for the Orchestrator-worker codegen loop
        - Progress updates via async generator
        - Conversation history persistence
    """

    def __init__(self):
        self.router = RouterAgent()
        self.chat_agent = ChatAgent()
        self.custom_data_probing = CustomDataProbingAgent()
        self.data_summarizer = DataSummarizerAgent()
        self.goal_generator = GoalGeneratorAgent()
        self.metadata_extractor = MetadataExtractionAgent()
        self.planner = PlannerAgent()
        self.stylist = StylistAgent()
        self.codegen_pipeline = create_codegen_pipeline()
        self._stage_executor = PipelineStageExecutor(self)

    def build_context(
        self,
        *,
        user_request: str,
        files: List[Dict[str, Any]],
        provider: Optional[str],
        model_override: Optional[str],
        conversation_id: str,
        history: List[Dict],
        user_id: Optional[str] = None,
        path: str = "MANUAL",
        codegen_loop_limit: int = 3,
        summarizer_n_samples: int = 3,
        summarizer_summary_method: str = "default",
        run_options: Optional[PipelineRunOptions] = None,
        editor_code: str = "",
        editor_language: str = "",
        editor_artifact_stage: str = "",
        active_artifact_id: str = "",
    ) -> PipelineContext:
        return PipelineContext(
            user_request=user_request,
            files=files,
            provider=provider,
            model_override=model_override,
            conversation_id=conversation_id,
            history=list(history),
            user_id=user_id,
            path=path,
            codegen_loop_limit=codegen_loop_limit,
            summarizer_n_samples=summarizer_n_samples,
            summarizer_summary_method=summarizer_summary_method,
            run_options=run_options or PipelineRunOptions(),
            editor_code=editor_code or "",
            editor_language=editor_language or "",
            editor_artifact_stage=editor_artifact_stage or "",
            active_artifact_id=active_artifact_id or "",
        )

    def run_stage_sync(self, ctx: PipelineContext, stage: str) -> bool:
        """Run a single pipeline stage synchronously. Returns True if stopped."""
        return self._stage_executor.run_stage(ctx, stage)

    def run_all_sync(self, ctx: PipelineContext) -> None:
        """Run full pipeline synchronously until complete or stop_after."""
        self._stage_executor.run_until_complete(ctx)

    async def execute(
            self,
            user_request: str,
            files: List[Dict[str, Any]],
            provider: str,
            model_override: str,
            conversation_id: str,
            history: List[Dict],
            path: str="GUI", # or "MANUAL",
            summarizer_n_samples: int=3,
            summarizer_summary_method: str="default", # "default" or "llm" or "columns"
            goal_generator_n_samples: int=3,
            codegen_loop_limit: int = 3,
            run_options: Optional[PipelineRunOptions] = None,
            user_id: Optional[str] = None,
            editor_code: str = "",
            editor_language: str = "",
            editor_artifact_stage: str = "",
            active_artifact_id: str = "",
            ) -> AsyncGenerator[str, None]:
        """
        Executes the agent pipeline in a background thread and yields progress/CoT updates
        as JSON strings via an asyncio Queue.

        Args:
            user_request: The user's natural language request
            files: List of uploaded file dictionaries with 'name' and 'content'
            provider: LLM provider override
            model_override: Model name override
            conversation_id: Unique identifier for conversation persistence
            history: List of previous conversation messages
            path: Execution path — 'GUI' or 'MANUAL'
            summarizer_n_samples: Unused (retained for API compatibility).
            summarizer_summary_method: Unused (retained for API compatibility).
            goal_generator_n_samples: Unused (retained for API compatibility).
            codegen_loop_limit: Max visualization codegen iterations (default 3).
            Custom probing codegen uses ``pipeline.metadata_probe_max_codegen_loops`` separately.

        Yields:
            JSON strings with status updates, telemetry, and final response
        """
        assert path in ("GUI", "MANUAL"), "Invalid execution path specified."

        # Append User Message to history manually if tracking state locally
        user_text = user_request.strip()
        # if not user_text and files:
        #     user_text = "Analyze the attached file."

        history.append({
            "role": "user",
            "parts": [{"text": user_text}]
        })

        file_section = ""
        if files:
            file_section = "Attached Files Details:\n"
            file_section += "NOTE: All attached files are available in the working directory. Reference them by exact filename only.\n\n"
            for f in files:
                name = f.get('name', 'unknown')
                if f.get('on_disk'):
                    size = f.get('size')
                    size_note = f"{size} bytes" if size is not None else "on disk"
                    preview = f"[on disk: {size_note}]"
                else:
                    content = f.get('content', '')
                    preview = content[:500] + '...' if len(content) > 500 else content
                file_section += f"- {name}\nPreview:\n{preview}\n\n"

        # # Append User Message to history manually if tracking state locally
        # user_text = user_request.strip()
        # # if not user_text and files:
        # #     user_text = "Analyze the attached file."

        # history.append({
        #     "role": "user",
        #     "parts": [{"text": user_text}]
        # })

        # file_section = ""
        # if files:
        #     file_section = "Attached Files Details:\n"
        #     file_section += "NOTE: All attached files are available in the working directory. Reference them by exact filename only.\n\n"
        #     for f in files:
        #         name = f.get('name', 'unknown')
        #         content = f.get('content', '')
        #         preview = content[:500] + '...' if len(content) > 500 else content
        #         file_section += f"- {name}\nPreview:\n{preview}\n\n"

        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _sync_orchestrate():
            run_status = {"value": "complete"}
            try:
                def send_update(status_dict):
                    if ctx.recorder:
                        ctx.recorder.append_ndjson(status_dict)
                    out = dict(status_dict)
                    if ctx.recorder and out.get("status") in ("complete", "failed", "stage_complete"):
                        out = ctx.recorder.enrich_complete_payload(out)
                    st = out.get("status")
                    if st in ("complete", "failed"):
                        ctx.last_complete_payload = out
                        run_status["value"] = "failed" if st == "failed" else "complete"
                    line = json.dumps(out, default=str) + "\n"
                    asyncio.run_coroutine_threadsafe(queue.put(line), loop)

                def make_stream_callback(agent_name, filter_xml=False):
                    state = {"in_thought": False, "buffer": ""}

                    def callback(chunk: str):
                        if not filter_xml:
                            send_update(
                                {"type": "thought", "agent": agent_name, "chunk": chunk}
                            )
                            return

                        text_to_send_batch = ""
                        for char in chunk:
                            state["buffer"] += char
                            if not state["in_thought"]:
                                if "<thought>" in state["buffer"]:
                                    state["in_thought"] = True
                                    state["buffer"] = state["buffer"].split("<thought>")[-1]
                            else:
                                if "</thought>" in state["buffer"]:
                                    state["in_thought"] = False
                                    text_to_send_batch += state["buffer"].split("</thought>")[0]
                                    state["buffer"] = ""
                                else:
                                    if len(state["buffer"]) > 10:
                                        text_to_send_batch += state["buffer"][:-10]
                                        state["buffer"] = state["buffer"][-10:]

                        if text_to_send_batch:
                            send_update(
                                {
                                    "type": "thought",
                                    "agent": agent_name,
                                    "chunk": text_to_send_batch,
                                }
                            )

                    return callback

                ctx.send_update = send_update
                ctx.make_stream_callback = make_stream_callback
                self._stage_executor.ensure_recorder(ctx)
                persist_conversation_at_run_start(ctx, user_id)
                self._stage_executor.run_until_complete(ctx)

            except Exception as e:
                traceback.print_exc()
                err_msg = (str(e) or "").strip() or repr(e)
                if not (err_msg or "").strip():
                    err_msg = "Pipeline raised an exception with no message; check server logs."
                rec = ctx.recorder
                if rec is None:
                    rec = RunRecorder.start(
                        run_id=str(uuid.uuid4()),
                        conversation_id=conversation_id,
                        user_request=user_request,
                        files=files,
                        path=path if path in ("GUI", "MANUAL") else "GUI",
                    )
                    ctx.recorder = rec
                fail_payload = rec.finalize_failed(err_msg)
                ctx.last_complete_payload = fail_payload
                run_status["value"] = "failed"
                try:
                    persist_conversation_after_run(
                        ctx,
                        user_id=user_id,
                        status="failed",
                        complete_payload=fail_payload,
                    )
                except Exception as persist_exc:  # noqa: BLE001
                    logger.exception(
                        "Conversation persist failed after failed run: %s",
                        persist_exc,
                    )
                asyncio.run_coroutine_threadsafe(
                    queue.put(json.dumps(fail_payload, default=str) + "\n"),
                    loop,
                )
            finally:
                if ctx.last_complete_payload and run_status["value"] != "failed":
                    try:
                        persist_conversation_after_run(
                            ctx,
                            user_id=user_id,
                            status=run_status["value"],
                            complete_payload=ctx.last_complete_payload,
                        )
                    except Exception as persist_exc:  # noqa: BLE001
                        logger.exception(
                            "Conversation persist failed after successful run: %s",
                            persist_exc,
                        )
                asyncio.run_coroutine_threadsafe(queue.put(None), loop)

        ctx = self.build_context(
            user_request=user_request,
            files=files,
            provider=provider,
            model_override=model_override,
            conversation_id=conversation_id,
            history=history,
            user_id=user_id,
            path=path if path in ("GUI", "MANUAL") else "GUI",
            codegen_loop_limit=codegen_loop_limit,
            summarizer_n_samples=summarizer_n_samples,
            summarizer_summary_method=summarizer_summary_method,
            run_options=run_options or PipelineRunOptions(),
            editor_code=editor_code,
            editor_language=editor_language,
            editor_artifact_stage=editor_artifact_stage,
            active_artifact_id=active_artifact_id,
        )

        # Start background thread
        thread = threading.Thread(target=_sync_orchestrate)
        thread.start()

        # Yield from queue
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item
