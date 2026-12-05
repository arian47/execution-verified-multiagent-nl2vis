"""Probe-specific fence/JSON helpers for metadata codegen output."""

from __future__ import annotations

import ast
import re
from typing import Any, Optional, Tuple

from common.json_parse import decode_json_relaxed, parse_llm_json_payload
from agent_framework.utils.code_extraction import REPLACE_BLOCK_FENCE_MARKER, pick_best_code_fence

_FENCE_PY = re.compile(r"```(?:python|py)\s*([\s\S]*?)```", re.IGNORECASE)
_FENCE_ANY = re.compile(r"^```([^\n]*)\n([\s\S]*?)\n?```$", re.IGNORECASE)


def parse_json_from_llm(raw: str) -> Any:
    return parse_llm_json_payload(raw)


def unwrap_replace_block_from_patch_json(text: str) -> Optional[str]:
    t = (text or "").strip()
    if not t.startswith("{"):
        return None
    try:
        data = decode_json_relaxed(t)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    patches = data.get("patches")
    if not isinstance(patches, list) or not patches:
        return None
    p0 = patches[0]
    if not isinstance(p0, dict):
        return None
    rb = p0.get("replace_block")
    if isinstance(rb, str) and rb.strip():
        return rb.strip()
    return None


def extract_python_from_codegen_output(out: str) -> str:
    raw = out or ""
    candidate = ""
    m = _FENCE_PY.search(raw)
    if m:
        candidate = m.group(1).strip()
    else:
        candidate = raw.strip()
        if candidate.startswith("```"):
            candidate = _FENCE_PY.sub(r"\1", candidate) or candidate
            candidate = candidate.strip()

    unwrapped = unwrap_replace_block_from_patch_json(candidate)
    if unwrapped:
        candidate = unwrapped

    if candidate.strip() == REPLACE_BLOCK_FENCE_MARKER:
        fb = pick_best_code_fence(raw, prefer_python=True)
        if fb:
            candidate = fb.strip()

    if candidate.startswith("{") and '"patches"' in candidate:
        u2 = unwrap_replace_block_from_patch_json(candidate)
        if u2:
            candidate = u2
        if candidate.strip() == REPLACE_BLOCK_FENCE_MARKER:
            fb = pick_best_code_fence(raw, prefer_python=True)
            if fb:
                candidate = fb.strip()

    if (
        candidate.startswith("{")
        or '"replace_block"' in candidate[:800]
        or "SyntaxError" in candidate[:200]
    ):
        u3 = unwrap_replace_block_from_patch_json(candidate)
        if u3 and not u3.strip().startswith("{"):
            candidate = u3

    if not candidate.strip() or candidate.lstrip().startswith('{"reasoning"'):
        fb = pick_best_code_fence(raw, prefer_python=True)
        if fb and fb.strip():
            candidate = fb.strip()

    return candidate.strip()


def sanitize_python_candidate(code: str) -> str:
    c = (code or "").strip()
    if not c:
        return c

    m = _FENCE_PY.search(c)
    if m:
        return (m.group(1) or "").strip()

    whole = _FENCE_ANY.match(c)
    if whole:
        inner = (whole.group(2) or "").strip()
        m2 = _FENCE_PY.search(inner)
        if m2:
            return (m2.group(1) or "").strip()
        return inner
    return c


def ensure_valid_metadata_python(code: str, raw_output: str) -> str:
    c = sanitize_python_candidate(code)
    if c.strip() == REPLACE_BLOCK_FENCE_MARKER or REPLACE_BLOCK_FENCE_MARKER in c.splitlines()[:3]:
        raise ValueError(
            "Metadata pipeline output still contains __FULL_FILE_IN_FENCES_BELOW__ marker without real code fence content."
        )
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            if c.lstrip().startswith("```"):
                raise SyntaxError("markdown fence wrapper present")
            ast.parse(c, mode="exec")
            return c
        except SyntaxError as e:
            last_err = e
            fb = pick_best_code_fence(raw_output, prefer_python=True)
            if attempt == 0 and fb and fb.strip() and fb.strip() != c:
                c = sanitize_python_candidate(fb)
                continue
            raise ValueError(
                "Metadata pipeline output is not valid Python (often caused by JSON + replace_block "
                "escaping). The model should use replace_block = __FULL_FILE_IN_FENCES_BELOW__ and "
                "put the full script in a following markdown python fence."
            ) from last_err
    raise AssertionError("unreachable")


def extract_and_validate_python(fenced_text: str) -> Tuple[str, Optional[str], str]:
    from agentic.core.config import get_codegen_structured_json_response

    extracted = extract_python_from_codegen_output(fenced_text)
    if not extracted.strip():
        if get_codegen_structured_json_response():
            msg_local = (
                "Metadata pipeline produced no extractable Python. "
                "Expected WorkerCoder JSON with non-empty `script_source`, "
                "or legacy ```python``` / patch+fence output."
            )
        else:
            msg_local = (
                "Metadata pipeline produced no extractable Python. "
                "Expected a ```python``` fence or JSON patches with replace_block / "
                f"{REPLACE_BLOCK_FENCE_MARKER!r} plus a trailing fence."
            )
        return "", msg_local, fenced_text[:50000]
    try:
        cleaned = ensure_valid_metadata_python(extracted, fenced_text)
        return cleaned, None, cleaned
    except ValueError as e:
        return "", str(e), extracted
