"""Simple RAG hook for custom metadata probing (stub until wired)."""

from __future__ import annotations

from typing import Any, List


def fetch_probing_rag_snippets(
    query: str,
    *,
    file_name: str = "",
    column_tokens: List[str] | None = None,
    intent: str = "",
) -> List[str]:
    """
    Future: lightweight FTS / corpus snippets to guide metadata script codegen.
    Returns empty until simple RAG is implemented.
    """
    del query, file_name, column_tokens, intent
    return []


def format_rag_plan_section(snippets: List[str]) -> str:
    if not snippets:
        return ""
    lines = ["## Retrieval snippets (metadata extraction patterns)"]
    for i, snip in enumerate(snippets[:5], start=1):
        lines.append(f"{i}. {snip[:2000]}")
    return "\n".join(lines)
