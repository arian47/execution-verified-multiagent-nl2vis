import ast
import re
from typing import List, Optional

REPLACE_BLOCK_FENCE_MARKER = "```"


def _looks_like_html(content: str) -> bool:
    content_lower = content.lower()
    return (
        "<html" in content_lower
        or "<!doctype html" in content_lower
        or "<body" in content_lower
        or "<div" in content_lower
        or "<script" in content_lower
    )


def _looks_like_python(content: str) -> bool:
    return "def " in content or "class " in content or "import " in content or "print(" in content


def _loose_fence_extractions(raw: str) -> List[tuple[str, str]]:
    results = []
    lines = raw.split("\n")
    in_fence = False
    lang = ""
    content_lines = []

    for line in lines:
        if line.strip().startswith("```"):
            if not in_fence:
                in_fence = True
                lang = line.strip()[3:].strip().lower()
            else:
                in_fence = False
                results.append((lang, "\n".join(content_lines)))
                lang = ""
                content_lines = []
        elif in_fence:
            content_lines.append(line)

    if in_fence and content_lines:
        results.append((lang, "\n".join(content_lines)))

    return results


def _salvage_full_source_from_partial_json(raw: str) -> Optional[str]:
    """Extract full_source/script_source from truncated structured JSON responses."""
    for key in ("full_source", "script_source", "code"):
        m = re.search(
            rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"',
            raw,
            re.DOTALL,
        )
        if m and m.group(1).strip():
            return m.group(1).encode().decode("unicode_escape")
        m = re.search(
            rf'"{key}"\s*:\s*`((?:[^`\\]|\\.)*)`',
            raw,
            re.DOTALL,
        )
        if m and m.group(1).strip():
            return m.group(1)
    return None


def pick_best_code_fence(raw: str, *, prefer_python: bool = True) -> Optional[str]:
    """
    Best-effort program extraction from markdown fences.
    Looks for the best matching language block, falling back to heuristics if needed.
    """
    blocks = _loose_fence_extractions(raw)
    lang_order: tuple[str, ...]
    if prefer_python:
        lang_order = ("python", "py", "html", "javascript", "js", "d3", "")
    else:
        lang_order = ("html", "javascript", "js", "d3", "python", "py", "")

    for preferred in lang_order:
        for lang, content in blocks:
            if lang != preferred:
                continue
            body = content.strip()
            if not body:
                continue
            if preferred in ("python", "py"):
                try:
                    ast.parse(body, mode="exec")
                    return body
                except SyntaxError:
                    if _looks_like_python(body):
                        return body
            elif preferred in ("html", "javascript", "js", "d3"):
                if _looks_like_html(body):
                    return body
            else:
                if prefer_python and _looks_like_python(body):
                    return body
                if not prefer_python and _looks_like_html(body):
                    return body

    if not prefer_python:
        for lang, content in blocks:
            body = content.strip()
            if not body or lang in ("python", "py"):
                continue
            if lang in ("html", "javascript", "js", "d3") and _looks_like_html(body):
                return body
            if _looks_like_html(body):
                return body
    else:
        for _lang, content in blocks:
            body = content.strip()
            if not body:
                continue
            try:
                ast.parse(body, mode="exec")
                return body
            except SyntaxError:
                if _looks_like_python(body):
                    return body
            if _looks_like_html(body) and not prefer_python:
                return body

    salvaged = _salvage_full_source_from_partial_json(raw)
    if salvaged and salvaged.strip():
        return salvaged.strip()

    if prefer_python and _looks_like_python(raw):
        try:
            ast.parse(raw, mode="exec")
            return raw.strip()
        except SyntaxError:
            pass

    if not prefer_python and _looks_like_html(raw):
        return raw.strip()

    # Reject language-only fence markers (e.g. "```html" with no body).
    if blocks and all(not c.strip() for _, c in blocks):
        return None

    return None
