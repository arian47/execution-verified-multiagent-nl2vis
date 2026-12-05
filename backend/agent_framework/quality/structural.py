"""Gate 2 — structural validation per language profile."""

from __future__ import annotations

import re
from typing import Optional

from agent_framework.quality.completeness import peel_incomplete_html_script, peel_incomplete_python
from agent_framework.quality.languages import LanguageProfile
from agent_framework.quality.models import GateResult
from agent_framework.quality.static_python import check_python_undefined_names
from agent_framework.quality.taxonomy import (
    STRUCTURAL_MISSING_DATA_FILE,
    STRUCTURAL_PEELED_TRUNCATION,
    STRUCTURAL_SYNTAX_ERROR,
    STRUCTURAL_WRONG_ARTIFACT,
    TRANSPORT_INCOMPLETE_SOURCE,
)
from agent_framework.quality.transport import (
    check_source_completeness,
    check_viz_program_shape,
)
from agent_framework.tools.validator import validate_d3js, validate_python
from agent_framework.utils.data_files import basename_of


def run_structural_gate(
    source: str,
    profile: LanguageProfile,
    *,
    allow_peel: bool = True,
) -> tuple[GateResult, str]:
    """
    Validate structure; optionally peel truncated tail.
    Returns (gate result, possibly modified source).
    """
    code = source or ""
    was_peeled = False

    if allow_peel:
        if profile.profile_id == "python":
            peeled, was_peeled = peel_incomplete_python(code)
            if was_peeled:
                code = peeled
        else:
            peeled, was_peeled = peel_incomplete_html_script(code)
            if was_peeled:
                code = peeled

    completeness = check_source_completeness(
        code,
        language=profile.worker_language,
    )
    if not completeness.ok:
        return (
            GateResult(
                gate="structural",
                passed=False,
                failure_code=completeness.failure_code,
                message=completeness.message,
            ),
            code,
        )

    shape = check_viz_program_shape(code, language=profile.worker_language)
    if not shape.ok:
        if was_peeled:
            message = (
                "Truncation recovery removed chart code; regenerate the complete "
                "runnable program through fig.show() or equivalent. "
                f"{shape.message or ''}".strip()
            )
            failure_code = STRUCTURAL_PEELED_TRUNCATION
        else:
            message = shape.message or "Incomplete visualization program."
            failure_code = shape.failure_code or TRANSPORT_INCOMPLETE_SOURCE
        return (
            GateResult(
                gate="structural",
                passed=False,
                failure_code=failure_code,
                message=message,
            ),
            code,
        )

    if profile.profile_id != "python":
        lower = code.lower()
        looks_html = "<html" in lower or "<!doctype" in lower
        looks_python = (
            "import plotly" in lower
            or "import pandas" in lower
            or "import matplotlib" in lower
            or ("import " in lower and "def " in lower and not looks_html)
        )
        if looks_python and not looks_html:
            return (
                GateResult(
                    gate="structural",
                    passed=False,
                    failure_code=STRUCTURAL_WRONG_ARTIFACT,
                    message=(
                        "Expected a complete HTML document (D3), but extracted Python. "
                        "Output one ```html fenced block with <!DOCTYPE html>, <body>, and <script>."
                    ),
                ),
                code,
            )

    if profile.profile_id == "python":
        static_ok, static_code, static_msg = check_python_undefined_names(code)
        if not static_ok:
            return (
                GateResult(
                    gate="structural",
                    passed=False,
                    failure_code=static_code,
                    message=static_msg,
                ),
                code,
            )
        res = validate_python(code)
    else:
        res = validate_d3js(code)

    if not res.passed:
        errors = "; ".join(e.message for e in res.errors)
        return (
            GateResult(
                gate="structural",
                passed=False,
                failure_code=STRUCTURAL_SYNTAX_ERROR,
                message=errors,
            ),
            code,
        )

    return (
        GateResult(
            gate="structural",
            passed=True,
            details={"warnings": res.warnings if hasattr(res, "warnings") else []},
        ),
        code,
    )


def validate_referenced_data_files(
    source: str,
    *,
    file_context: str,
    known_filenames: Optional[list[str]] = None,
) -> Optional[GateResult]:
    """
    When code references read_csv("x.csv") or /api/file?path=x, warn if x not in context.
    Soft check: returns GateResult failure only for obvious missing files.
    """
    names = set(known_filenames or [])
    for m in re.finditer(r'read_csv\s*\(\s*["\']([^"\']+)["\']', source):
        names.add(m.group(1))
    for m in re.finditer(r'/api/file\?path=([^\s"\'&]+)', source):
        names.add(m.group(1))

    referenced: set[str] = set()
    for pattern in (
        r'read_csv\s*\(\s*["\']([^"\']+)["\']',
        r'open\s*\(\s*["\']([^"\']+)["\']',
        r'load\s*\(\s*["\']([^"\']+)["\']',
        r'd3\.json\s*\(\s*["\']([^"\']+)["\']',
        r'd3\.csv\s*\(\s*["\']([^"\']+)["\']',
        r'fetch\s*\(\s*["\']([^"\']+)["\']',
        r'["\'](/api/file\?path=([^"\']+))["\']',
    ):
        for m in re.finditer(pattern, source):
            raw = m.group(1).strip()
            normalized = basename_of(raw)
            if normalized:
                referenced.add(normalized)

    if not referenced:
        return None

    ctx_lower = (file_context or "").lower()
    known = {basename_of(n) or n for n in (known_filenames or [])}
    missing = [
        f
        for f in referenced
        if f not in known and f.lower() not in ctx_lower
    ]
    if not missing:
        return None

    return GateResult(
        gate="structural",
        passed=False,
        failure_code=STRUCTURAL_MISSING_DATA_FILE,
        message=f"Referenced data file(s) not found in context: {', '.join(missing)}",
        details={"missing": missing},
    )
