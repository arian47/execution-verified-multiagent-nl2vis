"""
Transport-layer validation for structured codegen JSON (full_file delivery).
Transport validation for WorkerCoder / CodegenHarness.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agent_framework.quality.taxonomy import (
    TRANSPORT_CODE_IN_REASONING,
    TRANSPORT_EMPTY_FULL_SOURCE,
    TRANSPORT_FAILURE,
    TRANSPORT_FENCE_TRANSPORT_DISABLED,
    TRANSPORT_FENCES_IN_FULL_SOURCE,
    TRANSPORT_INCOMPLETE_SOURCE,
    TRANSPORT_JSON_PARSE_FAILED,
    TRANSPORT_MISSING_FULL_SOURCE,
    TRANSPORT_REASONING_TOO_LONG,
    TRANSPORT_UNRESOLVED_MARKER,
)
from agent_framework.quality.completeness import find_script_blocks
from agent_framework.utils.language import is_javascript, is_python

REASONING_MAX_CHARS_FULL_FILE = 400

_MARKER = "__FULL_FILE_IN_FENCES_BELOW__"
_FENCE_RE = re.compile(r"```")


@dataclass
class TransportValidationResult:
    ok: bool
    failure_code: str = ""
    message: str = ""
    fix_hints: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "failure_code": self.failure_code,
            "message": self.message,
            "fix_hints": list(self.fix_hints),
        }


@dataclass
class ParseFailure:
    reason: str
    fix_instructions: List[str] = field(default_factory=list)
    truncated: bool = False


def looks_like_truncated_json(raw: str, parse_error: str = "") -> bool:
    """True only when the payload looks like incomplete JSON, not prose or fenced code."""
    text = (raw or "").strip()
    if not text:
        return False
    if parse_error and ("Expecting" in parse_error or "Unterminated" in parse_error):
        return True

    stripped = text.lstrip()
    if not (stripped.startswith("{") or stripped.startswith("[")):
        return False

    if stripped.startswith("{") and not stripped.rstrip().endswith("}"):
        return True
    if stripped.startswith("[") and not stripped.rstrip().endswith("]"):
        return True

    try:
        json.loads(text)
        return False
    except json.JSONDecodeError as exc:
        msg = str(exc)
        if "Extra data" in msg:
            return False
        return "Expecting" in msg or "Unterminated" in msg


def parse_failure_result(parse_error: str, *, raw_response: str = "") -> ParseFailure:
    truncated = looks_like_truncated_json(raw_response, parse_error)
    fixes: List[str] = []
    if truncated:
        fixes.append(
            f"Output was truncated mid-JSON. Keep reasoning under {REASONING_MAX_CHARS_FULL_FILE} "
            "characters and put the full program in full_source."
        )
        fixes.append("Close all strings, brackets, and braces; return one valid JSON object only.")
    else:
        fixes.append("Return exactly one JSON object matching the schema.")
        fixes.append(f"Keep reasoning under {REASONING_MAX_CHARS_FULL_FILE} characters.")
    return ParseFailure(reason=parse_error or TRANSPORT_JSON_PARSE_FAILED, fix_instructions=fixes, truncated=truncated)


def build_parse_repair_prompt(pf: ParseFailure, *, raw_response: str = "") -> str:
    lines = ["Repair pass (truncated JSON)." if pf.truncated else "Repair pass (JSON parse failed)."]
    lines.extend(f"- {x}" for x in pf.fix_instructions)
    if pf.truncated and raw_response:
        tail = raw_response[-400:]
        lines.append(f"Prior output tail (fix JSON only):\n{tail}")
    elif raw_response and not pf.truncated:
        lines.append(f"Parse error: {pf.reason}")
    return "\n".join(lines)


def _code_like_in_reasoning(reasoning: str) -> bool:
    r = reasoning or ""
    if "<html" in r.lower() or "<!doctype" in r.lower():
        return True
    if "import " in r or "def " in r or "class " in r:
        return True
    if "```" in r:
        return True
    return False


def validate_full_file_dict(parsed: Dict[str, Any]) -> TransportValidationResult:
    if not isinstance(parsed, dict):
        return TransportValidationResult(
            ok=False,
            failure_code=TRANSPORT_JSON_PARSE_FAILED,
            message="Response is not a JSON object.",
        )

    reasoning = str(parsed.get("reasoning") or "")
    if len(reasoning) > REASONING_MAX_CHARS_FULL_FILE:
        return TransportValidationResult(
            ok=False,
            failure_code=TRANSPORT_REASONING_TOO_LONG,
            message=f"reasoning exceeds {REASONING_MAX_CHARS_FULL_FILE} characters.",
        )

    if _code_like_in_reasoning(reasoning):
        return TransportValidationResult(
            ok=False,
            failure_code=TRANSPORT_CODE_IN_REASONING,
            message="Program body must be in full_source, not reasoning.",
        )

    full_source = parsed.get("full_source")
    if full_source is None:
        return TransportValidationResult(
            ok=False,
            failure_code=TRANSPORT_MISSING_FULL_SOURCE,
            message="full_source key is required.",
        )

    src = str(full_source)
    if not src.strip():
        return TransportValidationResult(
            ok=False,
            failure_code=TRANSPORT_EMPTY_FULL_SOURCE,
            message="full_source is empty.",
        )

    if _FENCE_RE.search(src):
        return TransportValidationResult(
            ok=False,
            failure_code=TRANSPORT_FENCES_IN_FULL_SOURCE,
            message="Markdown fences must not appear inside full_source.",
        )

    return TransportValidationResult(ok=True)


def validate_patches_list(patches: List[Dict[str, Any]], *, delivery: str = "patch") -> TransportValidationResult:
    if delivery != "patch":
        return TransportValidationResult(ok=True)
    for p in patches or []:
        rb = str(p.get("replace_block") or "")
        if rb.strip() == _MARKER:
            return TransportValidationResult(
                ok=False,
                failure_code=TRANSPORT_UNRESOLVED_MARKER,
                message="Unresolved full-file marker in replace_block.",
            )
        if str(p.get("body_transport") or "").lower() == "fence_follows":
            return TransportValidationResult(
                ok=False,
                failure_code=TRANSPORT_FENCE_TRANSPORT_DISABLED,
                message="fence_follows transport is disabled; inline body only.",
            )
        if _FENCE_RE.search(rb) and delivery == "full_file":
            return TransportValidationResult(
                ok=False,
                failure_code=TRANSPORT_FENCES_IN_FULL_SOURCE,
                message="Fences inside replace_block.",
            )
    return TransportValidationResult(ok=True)


def validate_logic_transport(
    parsed: Dict[str, Any],
    *,
    task_mode: str = "visualization",
    delivery: str = "full_file",
) -> TransportValidationResult:
    if delivery == "full_file":
        return validate_full_file_dict(parsed)
    if "patches" in parsed:
        return validate_patches_list(parsed.get("patches") or [], delivery=delivery)
    return validate_full_file_dict(parsed)


def check_source_completeness(source: str, *, language: str) -> TransportValidationResult:
    """Language-neutral completeness heuristics."""
    text = (source or "").strip()
    if not text:
        return TransportValidationResult(
            ok=False,
            failure_code=TRANSPORT_INCOMPLETE_SOURCE,
            message="Source is empty.",
        )

    if text.rstrip().endswith("...") or "\n..." in text or "pass  # TODO" in text:
        return TransportValidationResult(
            ok=False,
            failure_code=TRANSPORT_INCOMPLETE_SOURCE,
            message="Source appears truncated or placeholder-terminated.",
        )

    non_comment = [
        ln
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if non_comment and all(
        ln.strip().startswith("import ") or ln.strip().startswith("from ")
        for ln in non_comment
    ):
        return TransportValidationResult(
            ok=False,
            failure_code=TRANSPORT_INCOMPLETE_SOURCE,
            message="Source contains imports only; executable body required.",
        )

    if is_python(language):
        openers = text.count("(") - text.count(")")
        open_br = text.count("[") - text.count("]")
        open_curly = text.count("{") - text.count("}")
        if openers > 0 or open_br > 0 or open_curly > 0:
            return TransportValidationResult(
                ok=False,
                failure_code=TRANSPORT_INCOMPLETE_SOURCE,
                message="Unbalanced brackets suggest truncated Python source.",
            )
    elif is_javascript(language):
        for block in (match.group(1) for match in find_script_blocks(text)):
            ob = block.count("{") - block.count("}")
            op = block.count("(") - block.count(")")
            if ob > 0 or op > 0:
                return TransportValidationResult(
                    ok=False,
                    failure_code=TRANSPORT_INCOMPLETE_SOURCE,
                    message="Unbalanced braces in script suggest truncated HTML/JS.",
                )

    return TransportValidationResult(ok=True)


_VIZ_LIB_MARKERS = ("plotly", "matplotlib", "pyplot", "seaborn")
_CHART_CONSTRUCTION_MARKERS = (
    "go.figure",
    "make_subplots(",
    "add_trace(",
    "fig.show",
    "px.",
    "plt.",
    "sns.",
    ".plot(",
    ".bar(",
    ".hist(",
    ".scatter(",
    "go.scatter",
)


def has_viz_library(source: str) -> bool:
    low = (source or "").lower()
    return any(marker in low for marker in _VIZ_LIB_MARKERS)


def has_chart_construction(source: str) -> bool:
    low = (source or "").lower()
    return any(marker in low for marker in _CHART_CONSTRUCTION_MARKERS)


def check_viz_program_shape(source: str, *, language: str) -> TransportValidationResult:
    """Reject data-prep-only scripts when viz libraries are imported."""
    if not (is_python(language) or is_javascript(language)):
        return TransportValidationResult(ok=True)

    text = source or ""
    if is_javascript(language):
        low = text.lower()
        if "d3." not in low and "select(" not in low:
            return TransportValidationResult(
                ok=False,
                failure_code=TRANSPORT_INCOMPLETE_SOURCE,
                message="HTML/JS visualization requires a non-empty D3 or DOM script body.",
            )
        return TransportValidationResult(ok=True)

    if not has_viz_library(text):
        return TransportValidationResult(ok=True)
    if has_chart_construction(text):
        return TransportValidationResult(ok=True)

    low = text.lower()
    if "make_subplots" in low and "make_subplots(" not in low:
        return TransportValidationResult(
            ok=False,
            failure_code=TRANSPORT_INCOMPLETE_SOURCE,
            message=(
                "make_subplots imported but never called; include complete chart code "
                "through fig.show()."
            ),
        )

    return TransportValidationResult(
        ok=False,
        failure_code=TRANSPORT_INCOMPLETE_SOURCE,
        message=(
            "Data prep only; include complete chart code through fig.show() or equivalent."
        ),
    )


def enrich_execution_repair_feedback(
    code: str,
    failure_code: str,
    message: str,
    *,
    stderr: str = "",
    env_modules: Optional[List[str]] = None,
    search_snippets: Optional[List[str]] = None,
) -> str:
    """Structured, library-agnostic execution repair feedback."""
    from agent_framework.quality.execution_errors import format_structured_execution_repair

    _ = code  # reserved for future context-aware hints
    return format_structured_execution_repair(
        failure_code=failure_code,
        message=message,
        stderr=stderr,
        env_modules=env_modules,
        search_snippets=search_snippets,
    )


def format_transport_feedback(
    ctx: Dict[str, Any],
    *,
    delivery: str = "full_file",
) -> str:
    tv = ctx.get("transport_validation") or {}
    code = tv.get("failure_code") or ctx.get("reason") or TRANSPORT_FAILURE
    msg = tv.get("message") or ""
    lines = [
        "CODEGEN HARNESS — TRANSPORT REPAIR REQUIRED",
        f"failure_code={code}",
        f"delivery={delivery}",
    ]
    if msg:
        lines.append(f"detail={msg}")
    hints = tv.get("fix_hints") or []
    for h in hints:
        lines.append(f"- {h}")
    if delivery == "full_file":
        lines.append("- Put the entire runnable program in full_source (raw bytes, no markdown fences).")
    return "\n".join(lines)


def format_gate_feedback(gate: str, failure_code: str, message: str, *, stderr: str = "") -> str:
    from agent_framework.quality.execution_errors import repair_bullets_for_failure_code

    lines = [
        f"CODEGEN HARNESS — {gate.upper()} REPAIR REQUIRED",
        f"failure_code={failure_code}",
        f"detail={message}",
    ]
    for bullet in repair_bullets_for_failure_code(failure_code):
        lines.append(f"- {bullet}")
    if stderr:
        excerpt = stderr.strip()[-2000:]
        lines.append(f"runtime_stderr:\n{excerpt}")
    return "\n".join(lines)
