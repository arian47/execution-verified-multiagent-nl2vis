"""Visualization goal interpretation for custom metadata probing."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from agentic.data_probing.parsing import parse_json_from_llm

logger = logging.getLogger(__name__)


def interpret_visualization_goal(
    llm_fn: Callable[[str], str],
    *,
    user_request: str,
    intent: str,
    files: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    del files
    try:
        return _interpret_visualization_goal_impl(
            llm_fn,
            user_request=user_request,
            intent=intent,
        )
    except Exception as e:
        logger.warning("goal interpretation failed, using fallback: %s", e)
        return {
            "user_goal_explicit": bool((user_request or "").strip()),
            "interpreted_goal": (user_request or "")[:800],
            "confidence": 0.25,
            "reasoning": "fallback after interpretation failure",
        }


def _interpret_visualization_goal_impl(
    llm_fn: Callable[[str], str],
    *,
    user_request: str,
    intent: str,
) -> Dict[str, Any]:
    prompt = f"""You interpret the user's **data visualization goal** for a dataset pipeline.

Router intent: {intent!r}
User message:
{user_request}

Return **JSON only** (no markdown) with this shape:
{{
  "user_goal_explicit": true or false,
  "interpreted_goal": "short natural language visualization intent, or empty string",
  "confidence": 0.0 to 1.0,
  "reasoning": "2–3 short sentences only"
}}"""
    raw = llm_fn(prompt)
    data = parse_json_from_llm(raw)
    if not isinstance(data, dict):
        raise ValueError("goal interpretation must return a JSON object")
    return {
        "user_goal_explicit": bool(data.get("user_goal_explicit")),
        "interpreted_goal": str(data.get("interpreted_goal") or "").strip(),
        "confidence": float(data.get("confidence") or 0.0),
        "reasoning": str(data.get("reasoning") or ""),
    }
