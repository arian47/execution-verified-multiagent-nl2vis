"""Helpers for normalizing model / codegen outputs for API consumers."""

from __future__ import annotations

import re
from typing import Optional


_FENCE_WRAP = re.compile(
    r"^```[\w.+-]*\s*\r?\n(?P<body>[\s\S]*?)\r?\n```\s*$",
    re.MULTILINE,
)


def strip_outer_markdown_code_fence(text: Optional[str]) -> str:
    """
    If ``text`` is a single whole-string markdown code fence (e.g. from CodegenPipelineAdapter),
    return the inner body; otherwise return stripped ``text``.
    """
    t = (text or "").strip()
    if not t.startswith("```"):
        return t
    m = _FENCE_WRAP.match(t)
    if m:
        return (m.group("body") or "").strip("\n")
    return t
