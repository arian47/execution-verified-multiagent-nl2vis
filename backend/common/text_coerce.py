"""Coerce LLM JSON field values to safe prompt text."""

from __future__ import annotations

import json
from typing import Any


def coerce_llm_text(value: Any, *, default: str = "") -> str:
    """
    Normalize a value from LLM JSON for use in prompts and .strip() call sites.

    Non-string scalars and nested dict/list values are serialized instead of
    crashing downstream string operations.
    """
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value).strip()
    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2, default=str).strip()
    return str(value).strip()
