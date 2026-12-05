"""Canonical visualization language: python | javascript."""

from __future__ import annotations

from typing import Literal

WorkerLanguage = Literal["python", "javascript"]

_PYTHON_ALIASES = frozenset({"python", "py"})
_JAVASCRIPT_ALIASES = frozenset(
    {
        "javascript",
        "js",
        "d3js",
        "d3",
        "html/js",
        "html",
        "html_js_d3",
    }
)
_ALLOWED = frozenset({"python", "javascript"})


def normalize_language(value: str | None, *, default: WorkerLanguage = "python") -> WorkerLanguage:
    """
    Map legacy aliases to the canonical worker language.

    python / py → python
    javascript / js / d3js / html/js / html / html_js_d3 → javascript
    """
    lang = (value or "").strip().lower()
    if lang in _PYTHON_ALIASES:
        return "python"
    if lang in _JAVASCRIPT_ALIASES:
        return "javascript"
    if lang in _ALLOWED:
        return lang  # type: ignore[return-value]
    return default


def is_javascript(value: str | None) -> bool:
    return normalize_language(value) == "javascript"


def is_python(value: str | None) -> bool:
    return normalize_language(value) == "python"
