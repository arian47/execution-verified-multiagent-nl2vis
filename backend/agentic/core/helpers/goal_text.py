"""Goal text parsing and planner-facing goal question builders."""

from __future__ import annotations

import json
import re
from typing import Any, Dict

_GOAL_BOILERPLATE_MARKERS = (
    "combined dataset probing + metadata_extraction",
    "dataset pipeline (lida summarizer + goal generator)",
    "dataset pipeline (custom probing + metadata extraction)",
    "lida summarizer + goal generator path",
    "direct user request path",
)


def _fit_display(text: str, *, target_chars: int, purpose: str) -> str:
    from agent_framework.quality.context_budget import synthesize_text_sync

    return synthesize_text_sync(text or "", purpose=purpose, target_chars=target_chars)


def _is_boilerplate_goal_text(text: str) -> bool:
    lowered = (text or "").strip().lower()
    if not lowered:
        return False
    return any(marker in lowered for marker in _GOAL_BOILERPLATE_MARKERS)


def dataset_pipeline_goal_question(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, default=str)


def lida_pipeline_goal_question(
    *,
    data_summary: Dict[str, Any],
    goal: Dict[str, Any],
    intent: str,
    user_request: str,
) -> str:
    """Build planner-facing goal text for the LIDA summarizer path."""
    from agentic.core.helpers.run_summary import pipeline_metadata_extraction_block

    payload = {
        "intent": intent,
        "user_request": user_request,
        "metadata_path": "lida_summarizer",
        "generated_goal": goal,
        "data_summary": pipeline_metadata_extraction_block(data_summary),
    }
    return json.dumps(payload, indent=2, default=str)


def resolve_visualization_goal_display(
    *,
    intent: str = "",
    generated_goal: Dict[str, Any] | None = None,
    probe_output: Dict[str, Any] | None = None,
    effective_request: str = "",
    user_request: str = "",
) -> Dict[str, Any] | None:
    """
    Resolve human-readable visualization goal fields for pipeline summaries.

    Returns None for chat intent (no visualization goal card).
    """
    if str(intent or "").strip() == "chat":
        return None

    base = parse_goal_for_display(generated_goal)
    probing = {}
    if isinstance(probe_output, dict):
        raw = probe_output.get("probing")
        if isinstance(raw, dict):
            probing = raw

    interpreted = str(probing.get("interpreted_visualization_goal") or "").strip()
    goal_reasoning = str(probing.get("goal_reasoning") or "").strip()

    if not base.get("visualization") and interpreted:
        base["visualization"] = _fit_display(
            interpreted, target_chars=500, purpose="visualization goal display"
        )
    if not base.get("headline") and interpreted:
        base["headline"] = _fit_display(
            interpreted, target_chars=500, purpose="visualization goal headline"
        )

    if not base.get("display_rationale") and goal_reasoning:
        if goal_reasoning != base.get("headline"):
            fitted = _fit_display(
                goal_reasoning, target_chars=800, purpose="visualization goal rationale"
            )
            base["rationale"] = fitted
            base["display_rationale"] = fitted

    req = (effective_request or user_request or "").strip()
    if not base.get("headline") and req:
        base["headline"] = _fit_display(
            req, target_chars=500, purpose="visualization goal headline from request"
        )
    if not base.get("user_request") and req:
        base["user_request"] = _fit_display(
            req, target_chars=500, purpose="visualization goal user request"
        )

    return base


def parse_goal_for_display(generated_goal: Dict[str, Any] | None) -> Dict[str, Any]:
    """Human-readable visualization goal fields for UI summaries."""
    goal = generated_goal or {}
    question_raw = str(goal.get("question") or "").strip()
    visualization = str(goal.get("visualization") or "").strip()
    rationale = str(goal.get("rationale") or "").strip()
    user_request = ""
    pipeline_note = ""
    headline = ""
    parsed_question: Dict[str, Any] | None = None

    if _is_boilerplate_goal_text(rationale):
        pipeline_note = rationale
        rationale = ""

    if question_raw.startswith("{"):
        try:
            parsed_question = json.loads(question_raw)
            if isinstance(parsed_question, dict):
                user_request = str(parsed_question.get("user_request") or "").strip()
                nested = parsed_question.get("generated_goal")
                if isinstance(nested, dict):
                    visualization = visualization or str(nested.get("visualization") or "").strip()
                    nested_rationale = str(nested.get("rationale") or "").strip()
                    if nested_rationale and not _is_boilerplate_goal_text(nested_rationale):
                        rationale = rationale or nested_rationale
                    headline = (
                        str(nested.get("visualization") or nested.get("question") or "").strip()
                        or headline
                    )
                probing_criteria = parsed_question.get("probing_criteria")
                if isinstance(probing_criteria, dict):
                    interpreted = str(
                        probing_criteria.get("interpreted_visualization_goal") or ""
                    ).strip()
                    if interpreted:
                        visualization = visualization or interpreted
                        headline = headline or interpreted
        except json.JSONDecodeError:
            parsed_question = None

    if visualization:
        headline = visualization
    elif user_request:
        headline = user_request
    elif not _is_boilerplate_goal_text(rationale):
        headline = rationale
    elif question_raw and not question_raw.startswith("{"):
        headline = _fit_display(
            question_raw, target_chars=400, purpose="visualization goal headline from question"
        )

    display_rationale = ""
    if rationale and rationale != headline and not _is_boilerplate_goal_text(rationale):
        display_rationale = rationale

    fitted_rationale = _fit_display(
        display_rationale, target_chars=800, purpose="visualization goal rationale"
    )
    return {
        "headline": _fit_display(headline or "", target_chars=500, purpose="visualization goal headline"),
        "user_request": _fit_display(
            user_request, target_chars=500, purpose="visualization goal user request"
        ),
        "visualization": _fit_display(
            visualization, target_chars=500, purpose="visualization goal display"
        ),
        "rationale": fitted_rationale,
        "display_rationale": fitted_rationale,
        "pipeline_note": _fit_display(
            pipeline_note, target_chars=240, purpose="visualization goal pipeline note"
        ),
        "is_boilerplate_rationale": _is_boilerplate_goal_text(str(goal.get("rationale") or "")),
        "question_preview": _fit_display(
            question_raw, target_chars=1200, purpose="visualization goal question preview"
        ),
        "question_truncated": len(question_raw) > 1200,
    }

