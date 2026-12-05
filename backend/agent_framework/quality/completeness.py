"""Deterministic truncation recovery (peel incomplete trailing blocks)."""

from __future__ import annotations

import ast
import re
from typing import List, Tuple

_SCRIPT_BLOCK_RE = re.compile(r"<script[^>]*>([\s\S]*?)</script>", re.IGNORECASE)


def find_script_blocks(html: str) -> List[re.Match[str]]:
    """<script> matches, including spans, in document order."""
    return list(_SCRIPT_BLOCK_RE.finditer(html or ""))


def peel_incomplete_python(source: str) -> Tuple[str, bool]:
    """
    Drop trailing lines until ast.parse succeeds.
    Returns (possibly shortened source, was_peeled).
    """
    text = (source or "").rstrip()
    if not text:
        return text, False

    try:
        ast.parse(text, mode="exec")
        return text, False
    except SyntaxError:
        pass

    lines = text.splitlines()
    if not lines:
        return text, False

    peeled = False
    while lines:
        candidate = "\n".join(lines).rstrip()
        if not candidate:
            break
        try:
            ast.parse(candidate, mode="exec")
            return candidate + "\n", peeled
        except SyntaxError:
            peeled = True
            if len(lines) <= 1:
                break
            lines = lines[:-1]

    return text, peeled


def peel_incomplete_html_script(source: str) -> Tuple[str, bool]:
    """
    If the last <script> block has unbalanced braces, remove it and retry.
    """
    text = source or ""
    scripts = find_script_blocks(text)
    if not scripts:
        return text, False

    last = scripts[-1]
    block = last.group(1)
    if block.count("{") == block.count("}") and block.count("(") == block.count(")"):
        return text, False

    trimmed = text[: last.start()] + text[last.end() :]
    return trimmed.rstrip(), True
