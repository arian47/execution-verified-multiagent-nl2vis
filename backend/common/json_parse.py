"""Relaxed JSON parsing for noisy LLM outputs."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from common.fenced_content import first_fenced_inner, strip_thought_tags


def decode_json_relaxed(s: str) -> Any:
    """
    Parse JSON from a string that may be surrounded by junk, or contain only
    a trailing JSON value (end-biased brace scan).
    """
    s = (s or "").strip()
    if not s:
        raise json.JSONDecodeError("Expecting value", s, 0)

    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for i, c in enumerate(s):
        if c not in "{[":
            continue
        try:
            obj, _end = decoder.raw_decode(s, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, (dict, list)):
            return obj

    candidates = sorted((i for i, c in enumerate(s) if c in "{["), reverse=True)
    last_err: Optional[Exception] = None
    for i in candidates:
        try:
            obj, end = decoder.raw_decode(s, i)
        except json.JSONDecodeError as e:
            last_err = e
            continue
        if s[end:].strip() != "":
            continue
        if isinstance(obj, (dict, list)):
            return obj
        last_err = json.JSONDecodeError("Root must be object or array", s, i)
    if last_err is not None:
        raise last_err
    raise json.JSONDecodeError("No JSON object or array found", s, 0)


def parse_first_json_object(raw: str) -> Optional[Dict[str, Any]]:
    """Parse the first decodable JSON object; trailing junk is ignored."""
    s = strip_thought_tags(raw or "")
    if not s:
        return None
    decoder = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(s, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_llm_json_payload(raw: str) -> Any:
    """Parse JSON from noisy LLM text with fence and junk tolerance."""
    body = strip_thought_tags(raw or "")
    candidates: list[str] = []
    inner = first_fenced_inner(body)
    if inner:
        candidates.append(inner)
    if body.strip():
        candidates.append(body.strip())
    last_err: Optional[Exception] = None
    for seg in candidates:
        try:
            return decode_json_relaxed(seg)
        except json.JSONDecodeError as e:
            last_err = e
            continue
    if last_err is not None:
        raise last_err
    raise json.JSONDecodeError("Empty or unparseable LLM response", raw or "", 0)


def parse_llm_json_dict(raw: str) -> Dict[str, Any]:
    payload = parse_llm_json_payload(raw)
    if not isinstance(payload, dict):
        raise json.JSONDecodeError("Expected JSON object", raw or "", 0)
    return payload
