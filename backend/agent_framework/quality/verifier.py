"""Gate 4 — optional LLM verifier and deterministic judge."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from agent_framework.quality.models import GateResult
from agent_framework.quality.taxonomy import (
    JUDGE_EMPTY_OUTPUT,
    JUDGE_NO_VIZ_ARTIFACT,
    VERIFIER_CHECKLIST_FAILED,
    VERIFIER_REJECTED,
)


async def run_optional_llm_verifier(
    *,
    goal: str,
    code: str,
    language: str,
    enabled: bool,
    call_llm_fn,
    fail_open_on_error: bool = True,
) -> GateResult:
    if not enabled:
        return GateResult(gate="verifier", passed=True, details={"skipped": True})

    from agent_framework.quality.context_budget import synthesize_code, synthesize_text

    goal_ctx = await synthesize_text(
        goal or "",
        purpose="LLM verifier: visualization goal",
        target_chars=1500,
    )
    code_ctx = await synthesize_code(
        code or "",
        purpose="LLM verifier: program source to check",
        target_chars=12000,
        language=language or "python",
    )
    prompt = (
        "You are a codegen verifier. Reply with JSON only:\n"
        '{"runs_clean": true, "matches_goal": true, "complete_program": true, "failure_codes": []}\n'
        f"Goal:\n{goal_ctx}\n\n"
        f"Language: {language}\n\n"
        f"Code:\n```\n{code_ctx}\n```\n"
        "Set runs_clean/matches_goal/complete_program to false if the code is incomplete or wrong for the goal."
    )
    try:
        res = await call_llm_fn(prompt)
        text = res.get("response_text", "")
        import json

        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            if fail_open_on_error:
                return GateResult(gate="verifier", passed=True, details={"skipped": True, "parse_failed": True})
            return GateResult(
                gate="verifier",
                passed=False,
                failure_code=VERIFIER_REJECTED,
                message="LLM verifier output was not parseable JSON.",
                details={"parse_failed": True},
            )
        data = json.loads(text[start : end + 1])
        if data.get("runs_clean") and data.get("complete_program") and data.get("matches_goal"):
            return GateResult(gate="verifier", passed=True, details=data)
        codes = data.get("failure_codes") or [VERIFIER_CHECKLIST_FAILED]
        return GateResult(
            gate="verifier",
            passed=False,
            failure_code=VERIFIER_REJECTED,
            message="LLM verifier rejected output.",
            details={"failure_codes": codes, **data},
        )
    except Exception as exc:
        if fail_open_on_error:
            return GateResult(
                gate="verifier",
                passed=True,
                details={"skipped": True, "error": str(exc)},
            )
        return GateResult(
            gate="verifier",
            passed=False,
            failure_code=VERIFIER_REJECTED,
            message="LLM verifier failed with an exception.",
            details={"error": str(exc)},
        )


def run_judge_gate(
    *,
    execution_passed: bool,
    artifact_count: int,
    code: str,
    enabled: bool,
) -> GateResult:
    """
    Optional LLM judge: reject when execution passed but output is effectively empty.
    """
    if not enabled:
        return GateResult(gate="verifier", passed=True, details={"judge_skipped": True})

    non_comment = [
        ln
        for ln in (code or "").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    import_only = non_comment and all(
        ln.strip().startswith("import ") or ln.strip().startswith("from ")
        for ln in non_comment
    )

    if execution_passed and (import_only or len(non_comment) < 2):
        return GateResult(
            gate="verifier",
            passed=False,
            failure_code=JUDGE_EMPTY_OUTPUT,
            message="Program executed but appears incomplete (imports only or too short).",
        )

    if execution_passed and artifact_count == 0 and "<html" in (code or "").lower():
        return GateResult(gate="verifier", passed=True, details={"judge_note": "html_no_artifact_metric"})

    if execution_passed and artifact_count == 0:
        from agent_framework.quality.transport import has_viz_library
        from execution.sandbox import is_viz_code

        if is_viz_code(code) or has_viz_library(code):
            return GateResult(
                gate="verifier",
                passed=False,
                failure_code=JUDGE_NO_VIZ_ARTIFACT,
                message=(
                    "Program ran but no chart was captured; build the planner chart and "
                    "end with fig.show() or plt.show() on the final figure."
                ),
            )

    return GateResult(gate="verifier", passed=True)
