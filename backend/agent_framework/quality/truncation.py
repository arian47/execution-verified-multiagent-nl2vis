"""
Detect LLM output truncation (token cap) and build continuation repair prompts.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from agent_framework.quality.taxonomy import TRANSPORT_OUTPUT_TRUNCATED
from agent_framework.quality.transport import looks_like_truncated_json

logger = logging.getLogger(__name__)


def get_worker_output_token_cap(agent_name: str = "worker_coder") -> int:
    from agentic.core.config import get_agent_max_output_tokens

    return get_agent_max_output_tokens(agent_name)


def _usage_count(usage_metadata: Optional[Dict[str, Any]]) -> int:
    if not usage_metadata:
        return 0
    for key in (
        "candidates_token_count",
        "completion_tokens",
        "output_tokens",
    ):
        raw = usage_metadata.get(key)
        if raw is not None:
            try:
                return int(raw)
            except (TypeError, ValueError):
                continue
    return 0


def is_output_truncated(
    usage_metadata: Optional[Dict[str, Any]],
    *,
    cap: Optional[int] = None,
    raw_response: str = "",
    finish_reason: Optional[str] = None,
    margin_ratio: float = 0.95,
    structured_output: bool = False,
) -> bool:
    """True when generation likely hit the output token ceiling."""
    if finish_reason:
        fr = str(finish_reason).upper()
        if fr in ("MAX_TOKENS", "LENGTH", "INCOMPLETE"):
            return True
        if "MAX" in fr and "TOKEN" in fr:
            return True

    if structured_output and raw_response and looks_like_truncated_json(raw_response):
        return True

    effective_cap = cap if cap is not None else get_worker_output_token_cap()
    if effective_cap <= 0:
        return False

    count = _usage_count(usage_metadata)
    if count <= 0:
        return False

    threshold = int(effective_cap * margin_ratio)
    truncated = count >= threshold
    if truncated:
        logger.info(
            "codegen output near token cap: count=%s cap=%s",
            count,
            effective_cap,
        )
    return truncated


def build_truncation_continue_feedback(
    prior_source: str,
    *,
    failure_detail: str = "",
    use_structured: bool = True,
) -> str:
    from agent_framework.quality.context_budget import synthesize_code_sync

    tail = synthesize_code_sync(
        prior_source or "",
        purpose="truncation repair: prior source core for continuation",
        target_chars=1200,
        language="python",
    )
    lines = [
        "CODEGEN HARNESS — OUTPUT TRUNCATION REPAIR REQUIRED",
        f"failure_code={TRANSPORT_OUTPUT_TRUNCATED}",
        "Model output hit the token limit or ended mid-response. Regenerate the ENTIRE runnable program.",
        "- Include all imports at the top.",
        "- Complete every statement; end with fig.show() or equivalent.",
    ]
    if use_structured:
        lines.append(
            "- Put the full program in full_source (no markdown fences inside JSON)."
        )
    else:
        lines.append(
            "- Output ONLY one complete ```python fenced block. No chain-of-thought or prose."
        )
    if failure_detail:
        lines.append(f"detail={failure_detail}")
    if tail:
        lines.append(f"prior_source_tail:\n{tail}")
    return "\n".join(lines)
