"""
Shared OpenAI-compatible chat completion streaming helpers.
"""

from __future__ import annotations

from typing import Any, Iterable, List


def iter_openai_chat_delta_text(delta: Any, *, include_reasoning: bool = True) -> Iterable[str]:
    """
    Yield text fragments from a streaming chat completion delta.

    Handles MiniMax-style ``reasoning_details``, ``reasoning_content``, and ``content``.
    """
    if delta is None:
        return

    if include_reasoning:
        reasoning_details = getattr(delta, "reasoning_details", None)
        if reasoning_details and isinstance(reasoning_details, list):
            for item in reasoning_details:
                if isinstance(item, dict) and item.get("type") == "reasoning.text":
                    text = item.get("text", "")
                    if text:
                        yield text

        reasoning_content = getattr(delta, "reasoning_content", "") or ""
        if reasoning_content:
            yield reasoning_content

    content = getattr(delta, "content", "") or ""
    if content:
        yield content


def combine_openai_message_text(message: Any, *, include_reasoning: bool = True) -> str:
    """Build full assistant text from a non-streaming chat completion message."""
    parts: List[str] = []
    if include_reasoning:
        reasoning = getattr(message, "reasoning_content", "") or ""
        if reasoning:
            parts.append(reasoning)
    content = getattr(message, "content", "") or ""
    if content:
        parts.append(content)
    return "".join(parts)
