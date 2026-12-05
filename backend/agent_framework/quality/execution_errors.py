"""
Structured runtime error taxonomy for codegen repair (library-agnostic).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from agent_framework.quality.taxonomy import (
    EXECUTION_NO_ARTIFACT,
    STRUCTURAL_PEELED_TRUNCATION,
    TRANSPORT_INCOMPLETE_SOURCE,
)

_ERROR_LINE_RE = re.compile(r"^([A-Za-z]\w*(?:Error|Exception)):\s*(.*)$", re.MULTILINE)
_DID_YOU_MEAN_RE = re.compile(r"Did you mean:\s*['\"]?([^'\"]+)['\"]?", re.IGNORECASE)


def parse_execution_error(stderr: str, message: str = "") -> Dict[str, Any]:
    """Extract error_type, name, message, suggestion from stderr or gate message."""
    combined = f"{stderr or ''}\n{message or ''}".strip()
    error_type = ""
    detail = ""
    suggestion = ""

    for m in _ERROR_LINE_RE.finditer(combined):
        error_type = m.group(1)
        detail = (m.group(2) or "").strip()

    if not error_type:
        for line in reversed(combined.splitlines()):
            line = line.strip()
            if re.match(r"^[A-Za-z]\w*(?:Error|Exception):", line):
                parts = line.split(":", 1)
                error_type = parts[0].strip()
                detail = parts[1].strip() if len(parts) > 1 else ""
                break

    for m in _DID_YOU_MEAN_RE.finditer(combined):
        suggestion = m.group(1).strip()
        break

    name = ""
    if error_type == "NameError" and detail:
        m = re.search(r"name\s+['\"]([^'\"]+)['\"]", detail, re.IGNORECASE)
        if m:
            name = m.group(1)
    elif error_type == "AttributeError" and detail:
        m = re.search(r"has no attribute\s+['\"]([^'\"]+)['\"]", detail, re.IGNORECASE)
        if m:
            name = m.group(1)
    elif error_type == "KeyError" and detail:
        m = re.search(r"['\"]([^'\"]+)['\"]", detail)
        if m:
            name = m.group(1)

    from agent_framework.quality.context_budget import synthesize_text_sync

    message = detail or synthesize_text_sync(
        combined,
        purpose="execution error parse: combined stderr/message",
        target_chars=400,
    )
    return {
        "error_type": error_type,
        "name": name,
        "message": message,
        "suggestion": suggestion,
    }


def repair_bullets_for_failure_code(failure_code: str) -> List[str]:
    """Gate-specific repair bullets (non-traceback)."""
    code = (failure_code or "").strip()
    if code == STRUCTURAL_PEELED_TRUNCATION:
        return [
            "Output was truncated; peeling removed chart code — regenerate the FULL program.",
            "Include every import, data load, chart construction, and fig.show() (or plt.show()).",
            "Do not stop mid-statement or mid-bracket; match planner library and stylist guide.",
        ]
    if code == EXECUTION_NO_ARTIFACT:
        return [
            "Script ran but no figure was captured in the sandbox.",
            "Call fig.show() or plt.show() on the final Plotly/matplotlib figure after building the chart.",
            "Use the planner visualization library (e.g. plotly express) through a complete chart body.",
        ]
    if code == TRANSPORT_INCOMPLETE_SOURCE:
        return [
            "Regenerate the complete runnable program in full_source — not a data-prep fragment.",
            "Include chart construction through fig.show() or plt.show() when using plotly/matplotlib.",
        ]
    return []


def repair_bullets_for_error(
    parsed: Dict[str, Any],
    *,
    env_modules: Optional[List[str]] = None,
) -> List[str]:
    """Human-readable repair bullets from parsed error."""
    et = parsed.get("error_type") or ""
    bullets: List[str] = []

    if et == "NameError":
        bullets.append(
            "Add missing imports for every alias used (pd, np, go, px, plt, sns) at the top of the file."
        )
        bullets.append("Regenerate the COMPLETE runnable program in full_source — not a fragment.")
        if parsed.get("name"):
            bullets.append(f"Undefined symbol: {parsed['name']}")
    elif et == "AttributeError":
        bullets.append(
            "Use an API that exists for the installed package version; check spelling of methods."
        )
        if parsed.get("suggestion"):
            bullets.append(f"Suggestion: {parsed['suggestion']}")
        elif parsed.get("name"):
            bullets.append(f"Invalid attribute: {parsed['name']}")
    elif et == "ImportError" or et == "ModuleNotFoundError":
        bullets.append(
            "Use only modules available in the current environment and keep planner/stylist intent intact "
            "when replacing missing dependencies."
        )
        if env_modules:
            bullets.append(
                f"Sample installed modules: {', '.join(str(m) for m in env_modules[:10])}"
            )
    elif et == "KeyError":
        bullets.append(
            "Use .get() or reshape/nested parsing that matches the file structure described in "
            "the planner plan and metadata probing output."
        )
        if parsed.get("name"):
            bullets.append(f"Missing key: {parsed['name']}")
    elif et:
        from agent_framework.quality.context_budget import synthesize_text_sync

        msg = synthesize_text_sync(
            str(parsed.get("message") or ""),
            purpose="execution repair bullet: error message",
            target_chars=200,
        )
        bullets.append(f"Fix {et}: {msg}")

    if not bullets:
        bullets.append(
            "Fix the runtime error and regenerate the complete program with all imports and chart logic."
        )
    return bullets


def format_structured_execution_repair(
    *,
    failure_code: str,
    message: str,
    stderr: str = "",
    env_modules: Optional[List[str]] = None,
    search_snippets: Optional[List[str]] = None,
) -> str:
    from agent_framework.quality.transport import format_gate_feedback

    parsed = parse_execution_error(stderr, message)
    bullets = repair_bullets_for_failure_code(failure_code)
    bullets.extend(repair_bullets_for_error(parsed, env_modules=env_modules))

    lines = [
        f"CODEGEN HARNESS — EXECUTION REPAIR REQUIRED",
        f"failure_code={failure_code}",
        f"error_type={parsed.get('error_type') or 'unknown'}",
        f"detail={message}",
    ]
    for b in bullets:
        lines.append(f"- {b}")
    from agent_framework.quality.context_budget import synthesize_text_sync

    if search_snippets:
        lines.append("reference_snippets:")
        for snip in search_snippets[:3]:
            lines.append(
                "  "
                + synthesize_text_sync(
                    snip or "",
                    purpose="execution repair: reference snippet",
                    target_chars=400,
                )
            )
    base = "\n".join(lines)
    if stderr:
        excerpt = synthesize_text_sync(
            stderr.strip(),
            purpose="execution repair: runtime stderr",
            target_chars=2000,
        )
        return f"{base}\n\nruntime_stderr:\n{excerpt}"
    return base
