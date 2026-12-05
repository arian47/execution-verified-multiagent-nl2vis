"""
WorkerCoder for the Orchestrator-Worker framework.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional

from agent_framework.agents.base_agent import AgentContext, AgentResult, BaseAgent, CodeDiff
from agent_framework.core.prompt_registry import create_prompt_registry
from agent_framework.quality.codegen_context import (
    build_codegen_core_contract,
    render_worker_prompt_fields_async,
    select_codegen_prompt_profile,
)
from agent_framework.quality.failure_trace import build_codegen_failure_trace
from agent_framework.quality.harness import CodegenHarness
from agent_framework.quality.languages import profile_from_worker_language
from agentic.core.config import (
    get_codegen_circuit_breaker_logic_model,
    get_codegen_deliver_partial,
    get_codegen_deliver_partial_debug,
    get_codegen_deliver_until_executable,
    get_codegen_efficiency_settings,
    get_codegen_execution_verify,
    get_codegen_merged_evaluators,
    get_codegen_structured_json_response,
    resolve_codegen_max_retries,
)

logger = logging.getLogger(__name__)


def _primary_file_content(context: AgentContext) -> str:
    assigned = context.assigned_files or {}
    if assigned:
        for name in ("visualization.py", "viz.py", "visualization.html", "index.html"):
            if name in assigned and str(assigned[name]).strip():
                return str(assigned[name])
        return str(next(iter(assigned.values()), ""))
    return str(context.prompt_overrides.get("current_file_content") or "")


class WorkerCoder(BaseAgent):
    """
    Isolated code executor, parameterized for Python or D3.js.
    Generation runs through CodegenHarness (transport, structural, execution gates).
    """

    @property
    def agent_name(self) -> str:
        return "worker_coder"

    def __init__(self, diagnostic_hook: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.registry = create_prompt_registry(load_legacy=True)
        self.diagnostic_hook = diagnostic_hook

    async def generate_code(
        self,
        context: AgentContext,
        max_retries: int = 3,
        stream_callback: Optional[Callable[[str], None]] = None,
        *,
        data_files: Optional[List[Dict[str, Any]]] = None,
    ) -> AgentResult:
        profile = profile_from_worker_language(context.language)
        raw_goal = context.prompt_overrides.get("goal", "")
        raw_plan = context.prompt_overrides.get("plan", "")
        raw_style = context.prompt_overrides.get("style", "")
        raw_file = context.prompt_overrides.get("file_context", "") or context.prompt_overrides.get(
            "file_section", ""
        )
        env_versions = (context.telemetry or {}).get("env_versions") or {}
        contract = build_codegen_core_contract(
            goal=raw_goal,
            plan=raw_plan,
            style=raw_style,
            file_section=raw_file,
            env_versions=env_versions if isinstance(env_versions, dict) else {},
        )
        env_modules = list(contract.get("python_modules") or [])

        execution_verify = get_codegen_execution_verify()
        efficiency = get_codegen_efficiency_settings()
        profile_name = str((context.telemetry or {}).get("codegen_profile") or efficiency.get("codegen_profile") or "auto")
        data_files_list = data_files or list(context.telemetry.get("data_files") or [])
        if profile_name == "auto":
            profile_name = "fast" if len((raw_goal or "")) < 400 and not data_files_list else "standard"
        if profile_name == "fast":
            max_retries = min(max_retries, int(efficiency.get("codegen_fast_max_loops", 3)) - 1)
        effective_retries = resolve_codegen_max_retries(max_retries, execution_verify=execution_verify)

        merged_evaluators = get_codegen_merged_evaluators()
        if profile_name == "standard" and data_files_list:
            merged_evaluators = merged_evaluators or bool(efficiency.get("codegen_merged_evaluators"))

        use_structured_default = get_codegen_structured_json_response()
        prompt_name = context.prompt_overrides.get(
            "prompt_template", "logic_implementer_full_file"
        )
        if use_structured_default and self.registry.has(f"{prompt_name}_structured"):
            prompt_name = f"{prompt_name}_structured"

        harness = CodegenHarness(
            execution_verify=execution_verify,
            merged_evaluators=merged_evaluators,
            diagnostic_hook=self.diagnostic_hook,
        )

        merged_data = data_files_list
        reliability = dict((context.telemetry or {}).get("reliability") or {})

        use_structured = self._resolve_use_structured()
        structured_state: Dict[str, Any] = {
            "force_fence": False,
            "fence_this_attempt": False,
            "force_fence_remaining": int(reliability.get("force_fence_remaining") or 0),
        }

        last_prior_source = ""

        async def generate_once(
            feedback: str,
            attempt_num: int = 1,
            last_failure_code: str = "",
        ) -> Dict[str, Any]:
            nonlocal last_prior_source
            # The harness owns the per-attempt fence decision (``fence_this_attempt``)
            # so the request format stays consistent with how the response is parsed.
            use_structured_attempt = use_structured and not (
                structured_state.get("force_fence")
                or structured_state.get("fence_this_attempt")
            )
            from agent_framework.quality.truncation import TRANSPORT_OUTPUT_TRUNCATED

            truncation_detected = last_failure_code == TRANSPORT_OUTPUT_TRUNCATED
            prompt_profile = select_codegen_prompt_profile(
                attempt_num=attempt_num,
                last_failure_code=last_failure_code,
                truncation_detected=truncation_detected,
            )
            fields = await render_worker_prompt_fields_async(
                contract,
                prompt_profile,
                feedback=feedback,
                prior_source_tail=last_prior_source,
                file_section=raw_file,
            )
            current_file_content = _primary_file_content(context)
            prompt = self.registry.render(
                prompt_name,
                goal=fields["goal"],
                plan=fields["plan"],
                style=fields["style"],
                file_context=fields["file_context"],
                current_file_content=current_file_content,
                feedback=feedback,
            )
            if not use_structured_attempt:
                prompt = re.sub(
                    r"# MACHINE-READABLE OUTPUT.*?(?=# OUTPUT CONTRACT)",
                    "",
                    prompt,
                    flags=re.DOTALL,
                )
                prompt = re.sub(
                    r"# OUTPUT CONTRACT.*?(?=# PYTHON RULES)",
                    "",
                    prompt,
                    flags=re.DOTALL,
                )
                prompt = re.sub(r"# TRANSPORT FAILURE MODES.*", "", prompt, flags=re.DOTALL)
                prompt = re.sub(
                    r"# REASONING / PLANNING BREVITY.*",
                    "",
                    prompt,
                    flags=re.DOTALL,
                )
                from agentic.core.reasoning_brevity import fence_output_addendum_for_profile

                prompt = (
                    prompt.rstrip()
                    + "\n\n"
                    + fence_output_addendum_for_profile(profile.profile_id).strip()
                    + "\n"
                )

            kwargs: Dict[str, Any] = {}
            from agent_framework.utils.provider_config import require_agent_provider
            from agent_framework.utils.provider_schema import (
                build_json_schema_kwargs,
                minimax_extra_kwargs,
            )

            provider = require_agent_provider(self.agent_name)
            kwargs.update(minimax_extra_kwargs(provider))

            if use_structured_attempt:
                from agent_framework.utils.json_schemas import (
                    LOGIC_IMPLEMENTER_FULL_FILE_JSON_SCHEMA,
                )

                kwargs.update(
                    build_json_schema_kwargs(
                        provider,
                        LOGIC_IMPLEMENTER_FULL_FILE_JSON_SCHEMA,
                        schema_name="worker_coder",
                    )
                )

            if stream_callback:
                stream_callback("<thought>Validating generated code...</thought>\n")

            llm_kwargs: Dict[str, Any] = dict(kwargs)
            if reliability.get("use_logic_model"):
                logic_model = get_codegen_circuit_breaker_logic_model()
                if logic_model:
                    llm_kwargs["model_override"] = logic_model

            llm_out = await self.call_llm(
                prompt=prompt,
                stream_callback=stream_callback,
                **llm_kwargs,
            )
            last_prior_source = llm_out.get("response_text") or last_prior_source
            return llm_out

        result = await harness.run_generation_loop(
            profile=profile,
            max_retries=effective_retries,
            generate_once=generate_once,
            extract_json_fn=self.extract_json,
            use_structured=use_structured,
            language=context.language,
            file_context=raw_file,
            goal=raw_goal,
            data_files=merged_data,
            call_llm_fn=self.call_llm,
            stream_callback=stream_callback,
            structured_state=structured_state,
            env_modules=env_modules,
            reliability_state=reliability,
        )

        quality = result.quality_report.to_dict()
        # Honor an explicit per-task target file from the orchestrator so multiple
        # workers don't all collide on the profile default (e.g. viz.py/index.html).
        target_file = (
            context.prompt_overrides.get("target_file")
            or result.target_file
            or profile.target_file
        )
        deliver_partial = get_codegen_deliver_partial() or get_codegen_deliver_until_executable()

        if result.shippable:
            return AgentResult(
                agent_id=context.agent_id,
                status="success",
                outputs={target_file: result.code},
                diffs=[
                    CodeDiff(
                        target_file=target_file,
                        search_block="",
                        replace_block=result.code,
                    )
                ],
                reasoning=f"Shippable after {result.quality_report.attempts} attempt(s).",
                usage_metadata=result.usage_metadata,
                quality_report=quality,
            )

        outputs: Dict[str, str] = {}
        diffs: List[CodeDiff] = []
        if deliver_partial and (result.code or "").strip():
            outputs[target_file] = result.code
            diffs = [
                CodeDiff(
                    target_file=target_file,
                    search_block="",
                    replace_block=result.code,
                )
            ]

        status = "partial" if outputs else "failure"
        if get_codegen_deliver_partial_debug() and self.diagnostic_hook:
            try:
                self.diagnostic_hook(
                    build_codegen_failure_trace(
                        code=result.code or "",
                        target_file=target_file,
                        quality_report=quality,
                        worker_status=status,
                    )
                )
            except Exception:
                logger.exception("diagnostic_hook codegen_failure_trace failed")

        return AgentResult(
            agent_id=context.agent_id,
            status=status,
            error=result.last_error
            or f"Codegen harness did not produce shippable code ({profile.profile_id}).",
            outputs=outputs,
            diffs=diffs,
            quality_report=quality,
            usage_metadata=result.usage_metadata,
        )

    def _resolve_use_structured(self) -> bool:
        from agentic.core.config import get_agent_config
        from agent_framework.utils.provider_config import require_agent_provider
        from agent_framework.utils.provider_schema import provider_skips_native_structured_json

        if not get_codegen_structured_json_response():
            return False

        agent_config = get_agent_config(self.agent_name)
        if not agent_config.get("use_structured_output", True):
            return False
        provider = require_agent_provider(self.agent_name)
        return not provider_skips_native_structured_json(provider)
