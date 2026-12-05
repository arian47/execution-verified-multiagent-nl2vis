"""
Shared budgeting facade over SynthesizerAgent.

Async helpers for pipeline call sites; sync helpers use invoke_llm_sync
for code paths that cannot become async.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from agent_framework.agents.synthesizer import SynthesizerAgent, head_tail_fallback
from agent_framework.core.prompt_registry import create_prompt_registry
from common.text_coerce import coerce_llm_text
from llm_providers.routing import invoke_llm_sync

logger = logging.getLogger(__name__)

_agent: Optional[SynthesizerAgent] = None
_registry = None


def _get_agent() -> SynthesizerAgent:
    global _agent
    if _agent is None:
        _agent = SynthesizerAgent()
    return _agent


def _get_registry():
    global _registry
    if _registry is None:
        _registry = create_prompt_registry(load_legacy=True)
    return _registry


async def synthesize_text(
    text: str,
    *,
    purpose: str,
    target_chars: int,
    stream_callback=None,
) -> str:
    return await _get_agent().synthesize_context(
        coerce_llm_text(text),
        purpose=purpose,
        target_chars=target_chars,
        stream_callback=stream_callback,
    )


async def synthesize_fields(
    fields: Dict[str, str],
    *,
    budgets: Dict[str, int],
    purpose: str,
    stream_callback=None,
) -> Dict[str, str]:
    coerced = {k: coerce_llm_text(v) for k, v in fields.items()}
    return await _get_agent().synthesize_context_fields(
        coerced,
        budgets=budgets,
        purpose=purpose,
        stream_callback=stream_callback,
    )


async def synthesize_code(
    source: str,
    *,
    purpose: str,
    target_chars: int,
    language: str = "python",
    stream_callback=None,
) -> str:
    return await _get_agent().synthesize_code(
        coerce_llm_text(source),
        purpose=purpose,
        target_chars=target_chars,
        language=language,
        stream_callback=stream_callback,
    )


def synthesize_text_sync(
    text: str,
    *,
    purpose: str,
    target_chars: int,
) -> str:
    """Sync context compress for non-async call sites."""
    raw = coerce_llm_text(text)
    if target_chars <= 0 or len(raw) <= target_chars:
        return raw

    prompt = _get_registry().render(
        "synthesizer_context",
        purpose=purpose or "Retain core facts for downstream codegen.",
        target_chars=str(target_chars),
        text=raw,
    )
    try:
        out = invoke_llm_sync(agent_name="synthesizer", prompt=prompt)
        synthesized = (out.get("response_text") or "").strip()
        if not synthesized:
            return head_tail_fallback(raw, target_chars)
        if len(synthesized) > target_chars * 2:
            return head_tail_fallback(synthesized, target_chars * 2)
        return synthesized
    except Exception:
        logger.exception("Sync synthesize_context failed; using head/tail fallback.")
        return head_tail_fallback(raw, target_chars)


def synthesize_code_sync(
    source: str,
    *,
    purpose: str,
    target_chars: int,
    language: str = "python",
) -> str:
    """Sync code compress for non-async call sites."""
    raw = coerce_llm_text(source)
    if target_chars <= 0 or len(raw) <= target_chars:
        return raw

    prompt = _get_registry().render(
        "synthesizer_code",
        purpose=purpose or "Retain core program structure for downstream use.",
        target_chars=str(target_chars),
        language=language or "python",
        source=raw,
    )
    try:
        out = invoke_llm_sync(agent_name="synthesizer", prompt=prompt)
        synthesized = (out.get("response_text") or "").strip()
        if not synthesized:
            return head_tail_fallback(raw, target_chars)
        if len(synthesized) > target_chars * 2:
            return head_tail_fallback(synthesized, target_chars * 2)
        return synthesized
    except Exception:
        logger.exception("Sync synthesize_code failed; using head/tail fallback.")
        return head_tail_fallback(raw, target_chars)


def prompt_field_budgets(max_total: int) -> Dict[str, int]:
    """Per-field caps shared by the async and sync codegen prompt fit."""
    return {
        "plan": max(250, max_total // 5),
        "style": max(200, max_total // 6),
        "file_context": max(300, max_total // 8),
        "goal": max(500, max_total // 2),
    }


def goal_refit_chars(fields: Dict[str, str], max_total: int) -> Optional[int]:
    """Tighter goal cap when the packed fields still overflow. None if they fit."""
    total = sum(len(fields[k]) for k in ("goal", "plan", "style", "file_context"))
    if total > max_total and len(fields["goal"]) > 400:
        leftover = max_total - (
            len(fields["plan"]) + len(fields["style"]) + len(fields["file_context"])
        )
        return max(400, leftover)
    return None


async def fit_prompt_budget(
    *,
    goal: str,
    plan: str,
    style: str,
    file_context: str,
    max_total: int,
    purpose: str = "WorkerCoder codegen prompt fields",
) -> Dict[str, str]:
    """
    Ensure goal+plan+style+file_context fit under max_total by synthesizing
    oversized fields (plan/style/file first, then goal).
    """
    goal = coerce_llm_text(goal)
    plan = coerce_llm_text(plan)
    style = coerce_llm_text(style)
    file_context = coerce_llm_text(file_context)
    total = len(goal) + len(plan) + len(style) + len(file_context)
    if total <= max_total:
        return {"goal": goal, "plan": plan, "style": style, "file_context": file_context}

    budgets = prompt_field_budgets(max_total)
    fields = await synthesize_fields(
        {
            "goal": goal,
            "plan": plan,
            "style": style,
            "file_context": file_context,
        },
        budgets=budgets,
        purpose=purpose,
    )

    refit = goal_refit_chars(fields, max_total)
    if refit is not None:
        fields["goal"] = await synthesize_text(
            fields["goal"],
            purpose=f"{purpose} (goal re-fit)",
            target_chars=refit,
        )
    return fields
