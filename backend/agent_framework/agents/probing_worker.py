"""
ProbingWorker for the Orchestrator-Worker framework.

A specialized worker that generates Python data extraction scripts for the
metadata probing flow. Bypasses the need for complex multi-agent synthesis
by running a tight generation/validation loop on a single Python file.
"""

import ast
import logging
import re
from typing import Any, Callable, Dict, Optional

from agentic.core.config import get_codegen_structured_json_response
from agent_framework.agents.base_agent import AgentContext, AgentResult, BaseAgent, CodeDiff
from agent_framework.core.prompt_registry import create_prompt_registry

logger = logging.getLogger(__name__)

# Re-use the replace marker logic for parsing legacy non-structured responses if needed.
REPLACE_BLOCK_FENCE_MARKER = "__FULL_FILE_IN_FENCES_BELOW__"

class ProbingWorker(BaseAgent):
    """
    Dedicated worker for the metadata probing flow.
    Metadata extraction script loop via ProbingWorker (`task_mode=metadata_extraction`).
    """

    @property
    def agent_name(self) -> str:
        # Re-use the existing logic implementer config (provider/model)
        return "worker_coder"

    def __init__(self):
        self.registry = create_prompt_registry(load_legacy=True)

    async def generate_extraction_script(
        self,
        context: AgentContext,
        max_retries: int = 2,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> AgentResult:
        """
        Generate and validate the python extraction script.
        """
        use_structured = get_codegen_structured_json_response()
        prompt_name = (
            "metadata_logic_implementer_structured"
            if use_structured
            else "metadata_logic_implementer"
        )
        
        goal = context.prompt_overrides.get("goal", "")
        plan = context.prompt_overrides.get("plan", "")
        file_section = context.prompt_overrides.get("file_section", "")
        assigned = context.assigned_files or {}
        current_file_content = context.prompt_overrides.get("current_file_content", "")
        if not current_file_content and assigned:
            current_file_content = next(iter(assigned.values()), "")

        feedback = ""
        last_error = ""
        script_code = ""

        for attempt in range(max_retries + 1):
            if stream_callback:
                stream_callback(f"<thought>Probing Worker attempt {attempt + 1}/{max_retries + 1}...</thought>\n")
                
            prompt = self.registry.render(
                prompt_name,
                goal=goal,
                plan=plan,
                file_context=file_section,
                current_file_content=current_file_content,
                feedback=feedback,
                style="Not applicable (metadata extraction only).",
            )

            from agentic.core.config import get_agent_config
            from agent_framework.utils.provider_config import require_agent_provider
            from agent_framework.utils.provider_schema import (
                build_json_schema_kwargs,
                minimax_extra_kwargs,
                provider_skips_native_structured_json,
            )

            agent_config = get_agent_config(self.agent_name)
            provider = require_agent_provider(self.agent_name)
            use_structured = False
            if get_codegen_structured_json_response() and agent_config.get(
                "use_structured_output", True
            ):
                if not provider_skips_native_structured_json(provider):
                    use_structured = True

            kwargs: Dict[str, Any] = dict(minimax_extra_kwargs(provider))

            if not use_structured:
                from agentic.core.reasoning_brevity import REASONING_BREVITY_FENCE_ADDENDUM

                prompt = re.sub(
                    r"# REASONING / PLANNING BREVITY.*",
                    "",
                    prompt,
                    flags=re.DOTALL,
                )
                prompt = prompt.rstrip() + "\n\n" + REASONING_BREVITY_FENCE_ADDENDUM.strip() + "\n"

            if use_structured:
                from agent_framework.utils.json_schemas import METADATA_SCRIPT_JSON_SCHEMA

                kwargs.update(
                    build_json_schema_kwargs(
                        provider,
                        METADATA_SCRIPT_JSON_SCHEMA,
                        schema_name="probing_worker",
                    )
                )

            llm_response = await self.call_llm(
                prompt=prompt,
                stream_callback=stream_callback,
                **kwargs
            )
            
            response_text = llm_response.get("response_text", "")
            logger.info(f"DEBUG PROBING LLM RESPONSE: {response_text!r}")
            
            if stream_callback:
                stream_callback(f"<thought>Validating extraction script...</thought>\n")
                
            script_code, validation_error = self._extract_and_validate(response_text, use_structured)
            
            if not validation_error:
                # Success
                return AgentResult(
                    agent_id=context.agent_id,
                    status="success",
                    outputs={"extract.py": script_code},
                    diffs=[
                        CodeDiff(
                            target_file="extract.py",
                            search_block="",
                            replace_block=script_code,
                        )
                    ],
                    reasoning=f"Generated script in {attempt + 1} attempts.",
                    usage_metadata=llm_response.get("usage_metadata", {}),
                )
            
            # Failed
            last_error = validation_error
            logger.warning(f"ProbingWorker validation failed on attempt {attempt + 1}: {validation_error}")
            feedback = self._build_retry_feedback(validation_error, use_structured)

        # Exhausted retries
        return AgentResult(
            agent_id=context.agent_id,
            status="failure",
            error=f"Failed to generate valid Python script after {max_retries + 1} attempts. Last error: {last_error}",
            outputs={"extract.py": script_code}, # return what we have
        )

    def _extract_and_validate(self, response_text: str, use_structured: bool) -> tuple[str, Optional[str]]:
        """
        Returns (code, error_message)
        """
        code = ""
        if use_structured:
            parsed = self.extract_json(response_text)
            if not parsed:
                # Fallback for models (like MiniMax) that ignore response_format
                import re
                m = re.search(r"```(?:python|py)\s*([\s\S]*?)```", response_text, re.IGNORECASE)
                if m:
                    code = m.group(1).strip()
                else:
                    return "", "Could not parse JSON from LLM response and no fallback code block found."
            else:
                code = parsed.get("script_source", "")
                if not code.strip():
                    return "", "JSON missing non-empty 'script_source' field."
        else:
            # Fallback legacy extraction (try to find ```python fences)
            from agent_framework.utils.code_extraction import pick_best_code_fence
            code = pick_best_code_fence(response_text, prefer_python=True)
            if not code:
                # Try finding JSON patches and replace_block
                parsed = self.extract_json(response_text)
                if parsed and "patches" in parsed:
                    for p in parsed["patches"]:
                        rb = p.get("replace_block", "")
                        if rb and rb != REPLACE_BLOCK_FENCE_MARKER:
                            code = rb
                            break
            if not code:
                return "", "Could not extract Python code from markdown fences."

        # Strip markdown fences if still present
        if code.lstrip().startswith("```"):
            return "", "Code still wrapped in markdown fences, must be raw Python."

        # Validate syntax
        try:
            ast.parse(code, mode="exec")
            return code, None
        except SyntaxError as e:
            return code, f"Syntax Error: {str(e)}"

    def _build_retry_feedback(self, error: str, use_structured: bool) -> str:
        fb = (
            "CRITICAL CORRECTION:\n"
            "- Return runnable Python only.\n"
            "- Keep imports stable and never shadow sys/json/pd/pandas.\n"
            f"- Prior attempt failure: {error}\n"
        )
        if use_structured:
            fb += (
                "- Return one JSON object with keys `reasoning` and `script_source` only. "
                "Put the entire Python program inside `script_source` as a JSON string. "
                "No markdown fences."
            )
        else:
            fb += (
                "- Do not wrap executable code in ```markdown fences.\n"
                "- If using JSON patches, set replace_block to "
                f"{REPLACE_BLOCK_FENCE_MARKER} and provide full script in ```python."
            )
        return fb
