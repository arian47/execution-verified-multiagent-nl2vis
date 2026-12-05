"""
Codegen pipeline adapter — synchronous entry for Orchestrator-Worker.

Exposes a synchronous ``.run()`` contract so ``AgentPipeline`` and metadata probing
can call one factory without async plumbing.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, Optional

from agent_framework.core.state import PipelinePhase, PipelineState
from agent_framework.quality.codegen_context import apply_codegen_worker_context

logger = logging.getLogger(__name__)


class CodegenPipelineAdapter:
    """
    Synchronous wrapper for Orchestrator-Worker visualization and ProbingWorker metadata codegen.

    Usage::

        pipeline = create_codegen_pipeline()
        code = pipeline.run(
            goal="...", plan="...", style="...",
            file_section="...", task_mode="visualization",
            max_loops=5, stream_callback=cb,
        )
    """

    def run(
        self,
        goal: str,
        plan: str,
        style: str,
        file_section: str = "",
        env_versions: Optional[Dict[str, Any]] = None,
        max_loops: int = 5,
        stream_callback: Optional[Callable] = None,
        task_mode: str = "visualization",
        diagnostic_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
        files: Optional[list] = None,
        codegen_profile: Optional[str] = None,
        merged_evaluators: Optional[bool] = None,
        initial_code: str = "",
    ) -> str:
        profile = codegen_profile or "auto"

        worker_fields = apply_codegen_worker_context(
            goal=goal,
            plan=plan,
            style=style,
            file_section=file_section,
            env_versions=env_versions,
            user_request=goal,
            interpreted_goal=self._extract_interpreted_goal(goal),
        )
        compact_goal = worker_fields["goal"]
        compact_plan = worker_fields["plan"]
        compact_style = worker_fields["style"]
        compact_file = worker_fields["file_context"]

        target_language = self._detect_language_from_context(
            compact_goal,
            compact_plan,
            compact_file,
            env_versions=env_versions,
        )
        file_contents: Dict[str, str] = {}
        base_code = (initial_code or "").strip()
        if base_code:
            primary_name = "visualization.py" if target_language == "python" else "visualization.html"
            file_contents[primary_name] = base_code

        state = PipelineState(
            phase=PipelinePhase.IDLE,
            target_language=target_language,
            goal=compact_goal,
            plan=compact_plan,
            style=compact_style,
            file_section=compact_file,
            user_request=goal,
            file_contents=file_contents,
            telemetry={
                "task_mode": task_mode,
                "max_loops": max_loops,
                "codegen_profile": profile,
                "env_versions": env_versions or {},
                "data_files": list(files or []),
            },
        )

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(
                    asyncio.run,
                    self._run_pipeline_async(
                        state,
                        task_mode=task_mode,
                        max_loops=max_loops,
                        stream_callback=stream_callback,
                        diagnostic_hook=diagnostic_hook,
                    ),
                ).result()
        else:
            result = asyncio.run(
                self._run_pipeline_async(
                    state,
                    task_mode=task_mode,
                    max_loops=max_loops,
                    stream_callback=stream_callback,
                    diagnostic_hook=diagnostic_hook,
                )
            )

        return result

    async def _run_pipeline_async(
        self,
        state: PipelineState,
        *,
        task_mode: str,
        max_loops: int,
        stream_callback: Optional[Callable],
        diagnostic_hook: Optional[Callable],
    ) -> str:
        if task_mode == "metadata_extraction":
            import ast

            from agent_framework.agents.base_agent import AgentContext
            from agent_framework.agents.probing_worker import ProbingWorker

            worker = ProbingWorker()
            assigned = dict(state.file_contents or {})
            ctx = AgentContext(
                agent_id="metadata_probe",
                assigned_files=assigned,
                prompt_overrides={
                    "goal": state.goal,
                    "plan": state.plan,
                    "file_section": state.file_section,
                    "current_file_content": next(iter(assigned.values()), "") if assigned else "",
                },
                telemetry=state.telemetry,
            )
            result = await worker.generate_extraction_script(
                context=ctx,
                max_retries=max_loops - 1 if max_loops > 0 else 0,
                stream_callback=stream_callback,
            )

            script = str(result.outputs.get("extract.py") or "").strip()
            if result.status == "success" and script:
                return f"```python\n{script}\n```"

            if script:
                try:
                    ast.parse(script, mode="exec")
                    lines = [
                        ln.strip()
                        for ln in script.splitlines()
                        if ln.strip() and not ln.strip().startswith("#")
                    ]
                    if lines:
                        return f"```python\n{script}\n```"
                except SyntaxError:
                    pass
            return ""

        from agent_framework.main import CodegenResult, run_pipeline

        data_files = list((state.telemetry or {}).get("data_files") or [])
        result = await run_pipeline(
            state=state,
            max_loops=max_loops,
            stream_callback=stream_callback,
            diagnostic_hook=diagnostic_hook,
            data_files=data_files,
        )

        if isinstance(result, CodegenResult):
            if diagnostic_hook:
                try:
                    diagnostic_hook(
                        {
                            "type": "codegen_result",
                            "codegen_status": result.status,
                            "failure_codes": result.failure_codes,
                            "last_gate": result.last_gate,
                            "execution_outcome": result.execution_outcome,
                            "regeneration_count": result.regeneration_count,
                            "reliability_round": result.reliability_round,
                            "total_attempts": result.total_attempts,
                            "strategies_applied": result.strategies_applied,
                        }
                    )
                except Exception:
                    logger.exception("diagnostic_hook codegen_result failed")
            return result.fenced_code

        return result

    @staticmethod
    def _extract_visualization_library(*texts: str) -> str:
        import re

        blob = " ".join(t for t in texts if t)
        m = re.search(
            r'"visualization_library"\s*:\s*"([^"]+)"',
            blob,
            re.IGNORECASE,
        )
        return (m.group(1) if m else "").strip().lower()

    @staticmethod
    def _extract_interpreted_goal(goal: str) -> str:
        import json

        text = (goal or "").strip()
        if not text:
            return ""
        try:
            payload = json.loads(text)
        except Exception:
            return ""
        if not isinstance(payload, dict):
            return ""
        direct = payload.get("interpreted_goal")
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
        probing = payload.get("probing_criteria")
        if isinstance(probing, dict):
            ig = probing.get("interpreted_visualization_goal")
            if isinstance(ig, str):
                return ig.strip()
        return ""

    @staticmethod
    def _detect_language_from_context(
        goal: str,
        plan: str,
        file_section: str,
        *,
        env_versions: Optional[Dict[str, Any]] = None,
    ) -> str:
        combined = f"{goal} {plan} {file_section}".lower()
        viz_lib = CodegenPipelineAdapter._extract_visualization_library(goal, plan)
        dep = env_versions if isinstance(env_versions, dict) else {}
        js_modules = dep.get("js_modules") or []
        py_modules = dep.get("python_modules") or dep.get("modules") or []

        if viz_lib:
            if any(x in viz_lib for x in ("plotly", "matplotlib", "seaborn", "python")):
                return "python"
            if any(x in viz_lib for x in ("d3", "html", "javascript")) and js_modules:
                return "javascript"

        if any(
            s in combined
            for s in ("plotly", "matplotlib", "seaborn", "pandas", "read_csv", "viz.py")
        ):
            return "python"

        if any(s in combined for s in ("no plotly", "no pandas", "vanilla javascript only")):
            return "javascript"

        if any(
            s in combined
            for s in ("world-110m", "topojson", "topology")
        ) or ("objects" in combined and "arcs" in combined):
            return "python"

        if ".json" in combined and not js_modules:
            return "python"

        if "d3.js" in combined or "d3js" in combined:
            if py_modules and not js_modules:
                return "python"
            if js_modules:
                return "javascript"

        python_signals = ("python", "matplotlib", "plotly", "seaborn", "pandas", ".py")
        js_signals = ("d3.js", "d3js", "javascript", "svg")
        html_deliverable = (
            "self-contained html" in combined
            or "index.html" in combined
            or ("html file" in combined and "plotly" not in combined)
        )

        py_score = sum(1 for s in python_signals if s in combined)
        js_score = sum(1 for s in js_signals if s in combined) + (2 if html_deliverable else 0)

        return "python" if py_score > js_score else "javascript"


def create_codegen_pipeline() -> CodegenPipelineAdapter:
    """Factory for the production Orchestrator-Worker codegen entry point."""
    return CodegenPipelineAdapter()


def create_orchestrator_worker() -> CodegenPipelineAdapter:
    """Alias for ``create_codegen_pipeline()``."""
    return create_codegen_pipeline()
