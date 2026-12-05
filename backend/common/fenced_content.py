"""Markdown fenced-block extraction for LLM responses."""

from __future__ import annotations

import re
from typing import List, Optional

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_FENCE_ANY_RE = re.compile(r"```([^\n`]*)\s*\n([\s\S]*?)```", re.IGNORECASE)


def strip_thought_tags(text: str) -> str:
    if not text:
        return ""
    return re.sub(
        r"<thought>.*?</thought>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()


def first_fenced_inner(body: str) -> Optional[str]:
    m = _FENCE_RE.search(body or "")
    if not m:
        return None
    return m.group(1).strip()


def extract_first_fenced_inner(raw: str, *, preferred_langs: Optional[List[str]] = None) -> Optional[str]:
    """Return first fenced block body (optionally filtered by language label)."""
    body = strip_thought_tags(raw or "")
    langs = {x.strip().lower() for x in (preferred_langs or []) if str(x).strip()}
    for m in _FENCE_ANY_RE.finditer(body):
        lang = (m.group(1) or "").strip().lower().split()[0] if (m.group(1) or "").strip() else ""
        if langs and lang not in langs:
            continue
        return (m.group(2) or "").strip()
    return None
