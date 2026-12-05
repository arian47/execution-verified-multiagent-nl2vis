"""
OrchestratorAgent module for the Orchestrator-Worker framework.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from agent_framework.agents.base_agent import BaseAgent
from agent_framework.core.prompt_registry import create_prompt_registry
from agent_framework.quality.context_budget import synthesize_fields
from agent_framework.utils.language import normalize_language
from agent_framework.utils.provider_config import require_agent_provider
from agentic.core.config import (
    get_codegen_orchestrator_decompose,
    get_codegen_orchestrator_max_tasks,
    get_codegen_structured_json_response,
)

logger = logging.getLogger(__name__)

_ALLOWED_LANGUAGES = {"python", "javascript"}

_DECOMPOSE_BUDGETS = {
    "goal": 2000,
    "plan": 2000,
    "style": 600,
    "file_section": 1500,
}


class TaskNode(BaseModel):
    task_id: str
    description: str
    target_files: List[str]
    language: Literal["python", "javascript"]
    dependencies: List[str] = Field(default_factory=list)
    concurrency: Literal["parallel", "sequential_locked"] = "parallel"
    prompt_template: str
    context_payload: Dict[str, Any] = Field(default_factory=dict)


class ExecutionPlan(BaseModel):
    plan_id: str
    target_language: Literal["python", "javascript"]
    tasks: List[TaskNode] = Field(default_factory=list)
    concurrency_strategy: Literal["parallel_merge", "sequential_lock", "hybrid"] = "hybrid"
    estimated_workers: int = 1


class OrchestratorAgent(BaseAgent):
    """
    The Planner/Orchestrator that decomposes visualization tasks for WorkerCoder.
    """

    def __init__(self):
        self.registry = create_prompt_registry(load_legacy=True)

    @property
    def agent_name(self) -> str:
        # Default to the same provider used by the planner
        return "planner"

    async def generate_plan(
        self,
        goal: str,
        plan_context: str,
        style: str,
        file_section: str,
        target_language: Literal["python", "javascript"],
        stream_callback=None,
    ) -> ExecutionPlan:
        """
        Decompose the task into a schema-validated ExecutionPlan.

        When orchestrator decomposition is enabled, this calls the planner model and
        asks for a flat list of worker tasks (one per file, decomposed by aspect with
        explicit deliverables). Workers do not spawn workers (bounded depth), and the
        number of tasks is capped. Any parse/validation failure falls back to a single
        task so simple visualizations stay one task.
        """
        target_language = normalize_language(target_language)  # type: ignore[assignment]

        if not get_codegen_orchestrator_decompose():
            return self._single_task_plan(
                goal, plan_context, style, file_section, target_language
            )

        try:
            payload = await self._call_orchestrator_llm(
                goal=goal,
                plan_context=plan_context,
                style=style,
                file_section=file_section,
                target_language=target_language,
                stream_callback=stream_callback,
            )
            plan = self._plan_from_payload(
                payload,
                goal=goal,
                plan_context=plan_context,
                style=style,
                file_section=file_section,
                target_language=target_language,
            )
            if plan is not None and plan.tasks:
                if stream_callback and len(plan.tasks) > 1:
                    stream_callback(
                        f"<thought>Orchestrator decomposed into {len(plan.tasks)} "
                        f"tasks.</thought>\n"
                    )
                return plan
        except Exception:
            logger.exception("Orchestrator decomposition failed; using single-task plan.")

        return self._single_task_plan(
            goal, plan_context, style, file_section, target_language
        )

    async def _call_orchestrator_llm(
        self,
        *,
        goal: str,
        plan_context: str,
        style: str,
        file_section: str,
        target_language: str,
        stream_callback=None,
    ) -> Optional[Dict[str, Any]]:
        from agent_framework.utils.json_schemas import ORCHESTRATOR_PLAN_JSON_SCHEMA
        from agent_framework.utils.provider_schema import (
            build_json_schema_kwargs,
            minimax_extra_kwargs,
            provider_skips_native_structured_json,
        )

        provider = require_agent_provider(self.agent_name)
        use_structured = get_codegen_structured_json_response() and not (
            provider_skips_native_structured_json(provider)
        )

        prompt = await self._build_decomposition_prompt(
            goal=goal,
            plan_context=plan_context,
            style=style,
            file_section=file_section,
            target_language=target_language,
            use_structured=use_structured,
            stream_callback=stream_callback,
        )

        kwargs: Dict[str, Any] = {}
        kwargs.update(minimax_extra_kwargs(provider))
        if use_structured:
            kwargs.update(
                build_json_schema_kwargs(
                    provider,
                    ORCHESTRATOR_PLAN_JSON_SCHEMA,
                    schema_name="orchestrator_plan",
                )
            )

        llm_out = await self.call_llm(prompt, stream_callback=stream_callback, **kwargs)
        return self.extract_json(llm_out.get("response_text", ""))

    async def _build_decomposition_prompt(
        self,
        *,
        goal: str,
        plan_context: str,
        style: str,
        file_section: str,
        target_language: str,
        use_structured: bool,
        stream_callback=None,
    ) -> str:
        contract = (
            'Return ONLY one JSON object: {"reasoning": "...", "target_language": '
            '"python|javascript", "tasks": [{"task_id": "task_1", "description": '
            '"...", "target_file": "viz.py", "language": "python"}]}.'
            if not use_structured
            else "Follow the provided JSON schema exactly."
        )
        compressed = await synthesize_fields(
            {
                "goal": goal,
                "plan": plan_context,
                "style": style,
                "file_section": file_section,
            },
            budgets=_DECOMPOSE_BUDGETS,
            purpose="Orchestrator task decomposition — keep goal, plan, style, and file facts",
            stream_callback=stream_callback,
        )
        return self.registry.render(
            "orchestrator_decompose",
            target_language=target_language,
            contract=contract,
            goal=compressed["goal"],
            plan=compressed["plan"],
            style=compressed["style"],
            file_section=compressed["file_section"],
        )

    def _plan_from_payload(
        self,
        payload: Optional[Dict[str, Any]],
        *,
        goal: str,
        plan_context: str,
        style: str,
        file_section: str,
        target_language: str,
    ) -> Optional[ExecutionPlan]:
        if not isinstance(payload, dict):
            return None
        raw_tasks = payload.get("tasks")
        if not isinstance(raw_tasks, list) or not raw_tasks:
            return None

        resolved_language = normalize_language(
            str(payload.get("target_language") or target_language),
            default=normalize_language(target_language),
        )
        if resolved_language not in _ALLOWED_LANGUAGES:
            resolved_language = normalize_language(target_language)

        max_tasks = get_codegen_orchestrator_max_tasks()
        tasks: List[TaskNode] = []
        seen_files: set[str] = set()
        for idx, raw in enumerate(raw_tasks[:max_tasks]):
            if not isinstance(raw, dict):
                continue
            language = normalize_language(
                str(raw.get("language") or resolved_language),
                default=resolved_language,  # type: ignore[arg-type]
            )
            if language not in _ALLOWED_LANGUAGES:
                language = resolved_language
            target_file = str(raw.get("target_file") or "").strip()
            if not target_file:
                target_file = "viz.py" if language == "python" else "index.html"
            if target_file in seen_files:
                continue
            seen_files.add(target_file)
            description = str(raw.get("description") or "").strip() or (
                "Implement the visualization."
            )
            task_id = str(raw.get("task_id") or f"task_{idx + 1}").strip() or f"task_{idx + 1}"
            # Focus each worker on its specific deliverable while preserving shared context.
            task_plan = plan_context
            if len(raw_tasks) > 1:
                task_plan = (
                    f"{plan_context}\n\nTHIS WORKER'S FILE: {target_file}\n"
                    f"DELIVERABLE: {description}"
                )
            tasks.append(
                TaskNode(
                    task_id=task_id,
                    description=description,
                    target_files=[target_file],
                    language=language,  # type: ignore[arg-type]
                    dependencies=[],
                    concurrency="parallel",
                    prompt_template="logic_implementer_full_file",
                    context_payload={
                        "goal": goal,
                        "plan": task_plan,
                        "style": style,
                        "file_context": file_section,
                        "target_file": target_file,
                    },
                )
            )

        if not tasks:
            return None

        try:
            return ExecutionPlan(
                plan_id="plan_1",
                target_language=resolved_language,  # type: ignore[arg-type]
                tasks=tasks,
                concurrency_strategy="parallel_merge",
                estimated_workers=len(tasks),
            )
        except ValidationError:
            logger.warning("ExecutionPlan validation failed for orchestrator payload.")
            return None

    @staticmethod
    def _single_task_plan(
        goal: str,
        plan_context: str,
        style: str,
        file_section: str,
        target_language: str,
    ) -> ExecutionPlan:
        """Deterministic single-task plan (legacy behavior / fallback)."""
        lang = normalize_language(target_language)
        target_file = "viz.py" if lang == "python" else "index.html"
        task_node = TaskNode(
            task_id="task_1",
            description="Implement the visualization script",
            target_files=[target_file],
            language=lang,  # type: ignore[arg-type]
            dependencies=[],
            concurrency="parallel",
            prompt_template="logic_implementer_full_file",
            context_payload={
                "goal": goal,
                "plan": plan_context,
                "style": style,
                "file_context": file_section,
                "target_file": target_file,
            },
        )
        return ExecutionPlan(
            plan_id="plan_1",
            target_language=lang,  # type: ignore[arg-type]
            tasks=[task_node],
            concurrency_strategy="parallel_merge",
            estimated_workers=1,
        )
