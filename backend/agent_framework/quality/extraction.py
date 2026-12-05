"""Extract program source from LLM responses."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from agent_framework.quality.transport import (
    TRANSPORT_JSON_PARSE_FAILED,
    build_parse_repair_prompt,
    parse_failure_result,
    validate_full_file_dict,
    validate_logic_transport,
)
from agent_framework.utils.code_extraction import (
    REPLACE_BLOCK_FENCE_MARKER,
    _looks_like_html,
    _looks_like_python,
    _salvage_full_source_from_partial_json,
    pick_best_code_fence,
)
from agent_framework.utils.language import is_javascript, is_python


def _prefer_python_fence(language: str) -> bool:
    return is_python(language)


def _artifact_language_mismatch(code: str, language: str) -> Optional[str]:
    body = (code or "").strip()
    if not body:
        return None
    if is_python(language):
        if _looks_like_html(body) and not _looks_like_python(body):
            return "Expected Python; extracted HTML."
        return None
    if is_javascript(language):
        if _looks_like_python(body) and not _looks_like_html(body):
            return "Expected HTML/JS; extracted Python."
    return None


def extract_from_response(
    response_text: str,
    *,
    use_structured: bool,
    language: str,
    extract_json_fn,
) -> Tuple[str, Optional[str], Optional[Dict[str, Any]]]:
    """
    Returns (code, error_message, parsed_dict).
    """
    if use_structured:
        parsed = extract_json_fn(response_text)
        if not parsed:
            fenced = pick_best_code_fence(
                response_text, prefer_python=_prefer_python_fence(language)
            )
            if fenced:
                return fenced, None, None
            salvaged = _salvage_full_source_from_partial_json(response_text)
            if salvaged:
                return salvaged, None, None
            pf = parse_failure_result("Could not parse JSON", raw_response=response_text)
            return "", build_parse_repair_prompt(pf, raw_response=response_text), None

        tv = validate_logic_transport(parsed, task_mode="visualization", delivery="full_file")
        if not tv.ok:
            return "", f"Transport: {tv.failure_code} — {tv.message}", parsed

        code = parsed.get("full_source", parsed.get("code", parsed.get("script_source", "")))
        if not code and parsed.get("patches"):
            code = (parsed["patches"][0] or {}).get("replace_block", "")
        if not str(code).strip():
            return "", "JSON missing code payload (full_source).", parsed
        return str(code).strip(), None, parsed

    prefer_py = _prefer_python_fence(language)
    code = pick_best_code_fence(response_text, prefer_python=prefer_py)
    if not code:
        salvaged = _salvage_full_source_from_partial_json(response_text)
        if salvaged:
            code = salvaged
    if not code:
        parsed = extract_json_fn(response_text)
        if parsed:
            code = str(
                parsed.get("full_source")
                or parsed.get("code")
                or parsed.get("script_source")
                or ""
            ).strip()
            if not code and parsed.get("patches"):
                for p in parsed["patches"]:
                    rb = p.get("replace_block", "")
                    if rb and rb != REPLACE_BLOCK_FENCE_MARKER:
                        code = rb
                        break
    if not code:
        return "", f"Could not extract {language} code from markdown fences.", None
    mismatch = _artifact_language_mismatch(code, language)
    if mismatch:
        return "", mismatch, None
    return code.strip(), None, None
