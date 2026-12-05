"""
Codegen quality harness — multi-gate validation loop around WorkerCoder generation.
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional

from agent_framework.quality.execution_eval import prepare_data_files_for_code
from agent_framework.quality.execution_verifier import run_execution_gate
from agent_framework.quality.extraction import extract_from_response
from agent_framework.quality.languages import LanguageProfile
from agent_framework.quality.models import GateResult, HarnessResult, QualityReport
from agent_framework.quality.structural import run_structural_gate, validate_referenced_data_files
from agent_framework.quality.taxonomy import (
    EXECUTION_FAILED,
    EXECUTION_HARNESS_ERROR,
    EXECUTION_NO_ARTIFACT,
    EXECUTION_SKIPPED_NOT_ALLOWED,
    OUTCOME_OK,
    OUTCOME_SKIPPED,
    TRANSPORT_EXTRACT_FAILED,
    TRANSPORT_INCOMPLETE_SOURCE,
    TRANSPORT_JSON_PARSE_FAILED,
    TRANSPORT_OUTPUT_TRUNCATED,
    VERIFIER_REJECTED,
)
from agent_framework.quality.transport import (
    check_source_completeness,
    enrich_execution_repair_feedback,
    format_gate_feedback,
    validate_full_file_dict,
)
from agent_framework.quality.truncation import (
    build_truncation_continue_feedback,
    get_worker_output_token_cap,
    is_output_truncated,
)
from agent_framework.quality.verifier import run_judge_gate, run_optional_llm_verifier
from agentic.core.config import (
    get_codegen_allow_execution_skipped_for_visualization,
    get_codegen_fence_downgrade_window,
    get_codegen_plan_then_body,
    get_codegen_staged_body_generation,
    get_codegen_verifier_fail_open,
)

logger = logging.getLogger(__name__)

_prompt_registry = None


def _minimal_fix_feedback(prior_feedback: str) -> str:
    """Repair-round note from the harness prompt registry."""
    global _prompt_registry
    if _prompt_registry is None:
        from agent_framework.core.prompt_registry import create_prompt_registry

        _prompt_registry = create_prompt_registry(load_legacy=True)
    return _prompt_registry.render(
        "harness_minimal_fix",
        prior_feedback=prior_feedback,
    )


class CodegenHarness:
    """
    Runs transport → structural → execution → optional verifier gates on generated code.
    """

    def __init__(
        self,
        *,
        execution_verify: bool = True,
        merged_evaluators: bool = False,
        judge_enabled: bool = True,
        diagnostic_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.execution_verify = execution_verify
        self.merged_evaluators = merged_evaluators
        self.judge_enabled = judge_enabled
        self.diagnostic_hook = diagnostic_hook

    def _emit_diagnostic(self, payload: Dict[str, Any]) -> None:
        if self.diagnostic_hook:
            try:
                self.diagnostic_hook(payload)
            except Exception:
                logger.exception("diagnostic_hook failed")

    def _resolve_data_filenames(
        self,
        code: str,
        data_files: Optional[List[Dict[str, Any]]],
        data_filenames: Optional[List[str]],
    ) -> List[str]:
        names = list(data_filenames or [])
        for item in data_files or []:
            if isinstance(item, dict) and item.get("name"):
                names.append(str(item["name"]))
        try:
            _data_dir, written, _missing = prepare_data_files_for_code(code, data_files)
            names.extend(written)
        except Exception:
            logger.exception("prepare_data_files_for_code failed")
        return list(dict.fromkeys(names))

    async def validate_extracted_source_async(
        self,
        code: str,
        profile: LanguageProfile,
        *,
        goal: str = "",
        file_context: str = "",
        data_filenames: Optional[List[str]] = None,
        data_files: Optional[List[Dict[str, Any]]] = None,
        call_llm_fn: Optional[Callable] = None,
        env_modules: Optional[List[str]] = None,
    ) -> tuple[Optional[str], QualityReport, str]:
        report = QualityReport(language_profile=profile.profile_id)
        current = code or ""

        struct_result, current = run_structural_gate(current, profile)
        report.gate_results.append(struct_result)
        if not struct_result.passed:
            report.failure_codes.append(struct_result.failure_code)
            return (
                format_gate_feedback(
                    "structural",
                    struct_result.failure_code,
                    struct_result.message,
                ),
                report,
                current,
            )

        known = self._resolve_data_filenames(current, data_files, data_filenames)
        data_check = validate_referenced_data_files(
            current,
            file_context=file_context,
            known_filenames=known,
        )
        if data_check and not data_check.passed:
            report.gate_results.append(data_check)
            report.failure_codes.append(data_check.failure_code)
            return (
                format_gate_feedback(
                    "structural",
                    data_check.failure_code,
                    data_check.message,
                ),
                report,
                current,
            )

        visualization_task = profile.profile_id == "python"
        try:
            exec_result = run_execution_gate(
                current,
                profile,
                data_files=data_files,
                enabled=self.execution_verify,
                visualization_task=visualization_task,
            )
        except Exception as exc:
            logger.exception("run_execution_gate failed")
            report.gate_results.append(
                GateResult(
                    gate="execution",
                    passed=False,
                    failure_code=EXECUTION_HARNESS_ERROR,
                    message=str(exc),
                )
            )
            report.failure_codes.append(EXECUTION_HARNESS_ERROR)
            return (
                format_gate_feedback("execution", EXECUTION_HARNESS_ERROR, str(exc)),
                report,
                current,
            )

        report.gate_results.append(exec_result)
        if not exec_result.passed:
            report.failure_codes.append(exec_result.failure_code)
            from agent_framework.quality.context_budget import synthesize_text_sync

            stderr = str((exec_result.details or {}).get("stderr") or "")
            report.stderr_excerpt = synthesize_text_sync(
                stderr,
                purpose="harness: runtime stderr excerpt for repair/diagnostics",
                target_chars=2000,
            )
            report.execution_outcome = exec_result.failure_code
            warning = str((exec_result.details or {}).get("warning") or "")
            if warning:
                report.gate_results[-1].details["execution_warning"] = warning
            search_snippets: List[str] = []
            if exec_result.failure_code == EXECUTION_FAILED:
                from agent_framework.quality.execution_errors import parse_execution_error
                from agent_framework.quality.repair_context import (
                    build_unified_repair_search_query,
                    fetch_repair_search_snippets,
                    should_search_for_repair,
                )
                from agentic.core.config import get_codegen_dependency_search_enabled

                parsed_err = parse_execution_error(stderr, exec_result.message)
                mismatch_diag = (exec_result.details or {}).get("dependency_diag")
                q = build_unified_repair_search_query(
                    execution_error=parsed_err,
                    mismatch_diag=mismatch_diag if isinstance(mismatch_diag, dict) else None,
                ) or stderr
                if get_codegen_dependency_search_enabled() and should_search_for_repair(
                    execution_error=parsed_err,
                    mismatch_diag=mismatch_diag if isinstance(mismatch_diag, dict) else None,
                ):
                    if q.strip():
                        search_snippets = fetch_repair_search_snippets(q)
                elif q.strip():
                    search_snippets = fetch_repair_search_snippets(q, max_queries=2)

            return (
                enrich_execution_repair_feedback(
                    current,
                    exec_result.failure_code,
                    exec_result.message,
                    stderr=stderr,
                    env_modules=env_modules,
                    search_snippets=search_snippets or None,
                ),
                report,
                current,
            )

        report.execution_outcome = str(
            (exec_result.details or {}).get("execution_outcome") or OUTCOME_OK
        )
        if (
            exec_result.passed
            and report.execution_outcome == OUTCOME_SKIPPED
            and not get_codegen_allow_execution_skipped_for_visualization()
        ):
            report.failure_codes.append(EXECUTION_SKIPPED_NOT_ALLOWED)
            return (
                format_gate_feedback(
                    "execution",
                    EXECUTION_SKIPPED_NOT_ALLOWED,
                    "Execution was skipped; runtime validation required for shippable visualization output.",
                ),
                report,
                current,
            )
        report.preview_artifact_count = int(
            (exec_result.details or {}).get("artifact_count") or 0
        )

        # Run the LLM verifier as a genuine second, independent pass whenever it is
        # enabled — execution and the verifier check different things (runs-clean vs
        # matches-goal/complete-program), so a clean execution must not bypass it
        # ("always run >=2 verification passes"). Fail closed unless execution is
        # disabled (then a verifier infra error should not hard-block the only path).
        if call_llm_fn and self.merged_evaluators:
            fail_open = get_codegen_verifier_fail_open() or not self.execution_verify
            v = await run_optional_llm_verifier(
                goal=goal,
                code=current,
                language=profile.worker_language,
                enabled=True,
                call_llm_fn=call_llm_fn,
                fail_open_on_error=fail_open,
            )
            report.gate_results.append(v)
            if not v.passed:
                report.failure_codes.append(v.failure_code or VERIFIER_REJECTED)
                return (
                    format_gate_feedback("verifier", v.failure_code, v.message),
                    report,
                    current,
                )

        judge = run_judge_gate(
            execution_passed=True,
            artifact_count=report.preview_artifact_count,
            code=current,
            enabled=self.judge_enabled,
        )
        report.gate_results.append(judge)
        if not judge.passed:
            report.failure_codes.append(judge.failure_code)
            return (
                format_gate_feedback("verifier", judge.failure_code, judge.message),
                report,
                current,
            )

        preview_ready = bool((exec_result.details or {}).get("preview_ready"))
        if visualization_task and report.preview_artifact_count == 0 and not preview_ready:
            report.failure_codes.append(EXECUTION_NO_ARTIFACT)
            hint = str(
                (exec_result.details or {}).get("preview_hint")
                or "No visualization captured for shippable codegen output."
            )
            return (
                enrich_execution_repair_feedback(
                    current,
                    EXECUTION_NO_ARTIFACT,
                    hint,
                    stderr=str((exec_result.details or {}).get("stderr") or ""),
                    env_modules=env_modules,
                ),
                report,
                current,
            )

        report.shippable = True
        return None, report, current

    def _staged_body_feedback(self, prior_feedback: str) -> str:
        return (
            "STAGED BODY PASS (plan-then-body):\n"
            "- Output ONE JSON object only.\n"
            "- reasoning: max 2–3 sentences (~400 characters), planning only.\n"
            "- full_source: the COMPLETE runnable program (no markdown fences inside the string).\n"
            "- Do not truncate; include all imports and chart logic.\n\n"
            f"Prior issue:\n{prior_feedback}\n"
        )

    async def run_generation_loop(
        self,
        *,
        profile: LanguageProfile,
        max_retries: int,
        generate_once: Callable[..., Awaitable[Dict[str, Any]]],
        extract_json_fn: Callable[[str], Optional[Dict[str, Any]]],
        use_structured: bool,
        language: str,
        file_context: str = "",
        goal: str = "",
        data_files: Optional[List[Dict[str, Any]]] = None,
        data_filenames: Optional[List[str]] = None,
        call_llm_fn: Optional[Callable] = None,
        stream_callback=None,
        structured_state: Optional[Dict[str, Any]] = None,
        env_modules: Optional[List[str]] = None,
        reliability_state: Optional[Dict[str, Any]] = None,
    ) -> HarnessResult:
        feedback = ""
        last_code = ""
        last_error = ""
        usage: Dict[str, Any] = {}
        final_report = QualityReport(language_profile=profile.profile_id)
        plan_then_body_used = False
        staged_body_used = False
        use_plan_then_body = get_codegen_plan_then_body()
        use_staged_body = get_codegen_staged_body_generation()
        transport_fail_count = 0
        transport_fail_reasons: List[str] = []
        state = structured_state if structured_state is not None else {}
        rel_state = reliability_state if reliability_state is not None else {}
        last_failure_code = ""
        output_cap = get_worker_output_token_cap()

        def _effective_structured() -> bool:
            # ``fence_this_attempt`` is a reversible per-attempt downgrade; ``force_fence``
            # remains honoured if a caller pins it externally.
            if state.get("force_fence") or state.get("fence_this_attempt"):
                return False
            return bool(use_structured)

        def _begin_attempt_fence() -> None:
            """Decide (and consume) the fence downgrade window for this attempt."""
            window = int(state.get("force_fence_remaining", 0) or 0)
            state["fence_this_attempt"] = bool(state.get("force_fence")) or window > 0
            if window > 0:
                state["force_fence_remaining"] = window - 1

        def _record_transport_failure(reason: str = "") -> None:
            nonlocal transport_fail_count
            transport_fail_count += 1
            if reason:
                transport_fail_reasons.append(reason)
                if len(transport_fail_reasons) > 3:
                    transport_fail_reasons.pop(0)
            repeated_reason = (
                len(transport_fail_reasons) >= 2
                and transport_fail_reasons[-1] == transport_fail_reasons[-2]
            )
            if transport_fail_count >= 3 or (transport_fail_count >= 2 and repeated_reason):
                # Downgrade to fenced output for a bounded window of upcoming attempts
                # instead of permanently — structured output gets another chance later
                # in the budget rather than being lost for the rest of the loop.
                state["force_fence_remaining"] = max(
                    int(state.get("force_fence_remaining", 0) or 0),
                    get_codegen_fence_downgrade_window(),
                )

        try:
            for attempt in range(max_retries + 1):
                attempt_num = attempt + 1
                if stream_callback:
                    stream_callback(
                        f"<thought>Codegen harness ({profile.profile_id}) "
                        f"attempt {attempt_num}/{max_retries + 1}...</thought>\n"
                    )

                _begin_attempt_fence()
                llm_out = await generate_once(feedback, attempt_num, last_failure_code)
                response_text = llm_out.get("response_text", "")
                usage = llm_out.get("usage_metadata") or usage
                finish_reason = llm_out.get("finish_reason")

                structured_attempt = _effective_structured()
                if is_output_truncated(
                    usage,
                    cap=output_cap,
                    raw_response=response_text,
                    finish_reason=finish_reason,
                    structured_output=structured_attempt,
                ):
                    last_error = "Output truncated at token limit"
                    last_failure_code = TRANSPORT_OUTPUT_TRUNCATED
                    _record_transport_failure(TRANSPORT_OUTPUT_TRUNCATED)
                    from agent_framework.utils.code_extraction import pick_best_code_fence

                    tail_src = (
                        pick_best_code_fence(
                            response_text,
                            prefer_python=(profile.profile_id == "python"),
                        )
                        or last_code
                        or response_text
                    )
                    feedback = build_truncation_continue_feedback(
                        tail_src,
                        failure_detail=last_error,
                        use_structured=structured_attempt,
                    )
                    self._emit_diagnostic(
                        {
                            "codegen_gate_failed": "transport",
                            "failure_code": TRANSPORT_OUTPUT_TRUNCATED,
                            "attempt": attempt_num,
                            "candidates_token_count": usage.get("candidates_token_count")
                            or usage.get("completion_tokens"),
                            "output_token_cap": output_cap,
                        }
                    )
                    continue

                code, extract_err, parsed = extract_from_response(
                    response_text,
                    use_structured=_effective_structured(),
                    language=language,
                    extract_json_fn=extract_json_fn,
                )
                last_code = code

                if extract_err:
                    last_error = extract_err
                    last_failure_code = TRANSPORT_EXTRACT_FAILED
                    _record_transport_failure(TRANSPORT_EXTRACT_FAILED)
                    self._emit_diagnostic(
                        {
                            "codegen_gate_failed": "transport",
                            "failure_code": TRANSPORT_EXTRACT_FAILED,
                            "attempt": attempt_num,
                        }
                    )
                    if (
                        use_plan_then_body
                        and not plan_then_body_used
                        and attempt < max_retries
                    ):
                        plan_then_body_used = True
                        feedback = self._staged_body_feedback(extract_err)
                        continue
                    feedback = extract_err
                    continue

                if parsed and _effective_structured():
                    tv = validate_full_file_dict(parsed)
                    if not tv.ok:
                        last_error = f"{tv.failure_code}: {tv.message}"
                        last_failure_code = tv.failure_code
                        _record_transport_failure(tv.failure_code or TRANSPORT_JSON_PARSE_FAILED)
                        fb = format_gate_feedback("transport", tv.failure_code, tv.message)
                        if use_plan_then_body and not plan_then_body_used and attempt < max_retries:
                            plan_then_body_used = True
                            feedback = self._staged_body_feedback(fb)
                            continue
                        feedback = fb
                        continue

                comp = check_source_completeness(code, language=profile.worker_language)
                if not comp.ok:
                    last_error = comp.message
                    last_failure_code = comp.failure_code
                    _record_transport_failure(comp.failure_code or TRANSPORT_INCOMPLETE_SOURCE)
                    fb = format_gate_feedback("transport", comp.failure_code, comp.message)
                    if (
                        (use_plan_then_body or use_staged_body)
                        and comp.failure_code == TRANSPORT_INCOMPLETE_SOURCE
                        and not staged_body_used
                        and attempt < max_retries
                    ):
                        staged_body_used = True
                        feedback = self._staged_body_feedback(fb)
                        continue
                    feedback = fb
                    continue

                known_names = self._resolve_data_filenames(code, data_files, data_filenames)
                fb, report, final_code = await self.validate_extracted_source_async(
                    code,
                    profile,
                    goal=goal,
                    file_context=file_context,
                    data_filenames=known_names,
                    data_files=data_files,
                    call_llm_fn=call_llm_fn,
                    env_modules=env_modules,
                )
                last_code = final_code
                report.attempts = attempt_num
                final_report = report

                if fb is None and report.shippable:
                    self._emit_diagnostic(
                        {
                            "type": "codegen_diagnostic",
                            "codegen_quality": report.to_dict(),
                            "execution_outcome": report.execution_outcome,
                            "preview_artifact_count": report.preview_artifact_count,
                            "shippable": True,
                        }
                    )
                    return HarnessResult(
                        shippable=True,
                        code=final_code,
                        target_file=profile.target_file,
                        quality_report=report,
                        usage_metadata=usage,
                    )

                last_error = fb or last_error
                feedback = fb or last_error
                if report.failure_codes:
                    last_failure_code = report.failure_codes[-1]
                    if rel_state is not None:
                        counts = rel_state.setdefault("failure_code_counts", {})
                        counts[last_failure_code] = int(counts.get(last_failure_code, 0)) + 1
                gate_failed = report.gate_results[-1].gate if report.gate_results else "unknown"
                # Execution repairs after round 1: prefer a minimal targeted fix over a
                # full rewrite. Transport/structural failures still want full regeneration.
                if attempt_num >= 2 and gate_failed == "execution" and feedback:
                    feedback = _minimal_fix_feedback(feedback)
                from agent_framework.quality.context_budget import synthesize_text_sync

                self._emit_diagnostic(
                    {
                        "type": "codegen_diagnostic",
                        "codegen_gate_failed": gate_failed,
                        "failure_codes": report.failure_codes,
                        "attempt": attempt_num,
                        "stderr_excerpt": synthesize_text_sync(
                            report.stderr_excerpt or "",
                            purpose="harness diagnostic: stderr excerpt",
                            target_chars=500,
                        ),
                        "codegen_quality": report.to_dict(),
                    }
                )
        except Exception as exc:
            logger.exception("CodegenHarness.run_generation_loop failed")
            final_report.shippable = False
            final_report.failure_codes.append(EXECUTION_HARNESS_ERROR)
            if not final_report.attempts:
                final_report.attempts = max_retries + 1
            return HarnessResult(
                shippable=False,
                code=last_code,
                target_file=profile.target_file,
                quality_report=final_report,
                last_error=str(exc),
                usage_metadata=usage,
            )

        final_report.shippable = False
        if not final_report.attempts:
            final_report.attempts = max_retries + 1
        # Retries exhausted: escalate with a compact debug packet (the worker also
        # emits the full codegen_failure_trace) so the failure is actionable.
        from agent_framework.quality.reliability_loop import classify_retry_branch

        suggested_branch = classify_retry_branch(None, last_failure_code).value
        self._emit_diagnostic(
            {
                "type": "codegen_diagnostic",
                "codegen_escalation": True,
                "escalation_hint": {
                    "failure_class": last_failure_code,
                    "suggested_branch": suggested_branch,
                    "last_gate": (
                        final_report.gate_results[-1].gate
                        if final_report.gate_results
                        else ""
                    ),
                },
                "attempts": final_report.attempts,
                "failure_codes": final_report.failure_codes,
                "last_gate": (
                    final_report.gate_results[-1].gate
                    if final_report.gate_results
                    else ""
                ),
                "last_error": (last_error or "")[:500],
            }
        )
        return HarnessResult(
            shippable=False,
            code=last_code,
            target_file=profile.target_file,
            quality_report=final_report,
            last_error=last_error,
            usage_metadata=usage,
        )
