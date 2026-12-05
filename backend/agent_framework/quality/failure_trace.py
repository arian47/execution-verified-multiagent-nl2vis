"""Build pipeline-run payloads when codegen is not shippable (debug trace only)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

MAX_DEBUG_CODE_CHARS = 80_000


def _synthesize_excerpt(text: str, *, target_chars: int) -> str:
    from agent_framework.quality.context_budget import synthesize_text_sync

    return synthesize_text_sync(
        text,
        purpose="failure trace: stderr excerpt",
        target_chars=target_chars,
    )


def last_failed_gate(quality_report: Optional[Dict[str, Any]]) -> str:
    if not quality_report:
        return ""
    for gr in reversed(quality_report.get("gate_results") or []):
        if isinstance(gr, dict) and not gr.get("passed"):
            return str(gr.get("gate") or "")
    return ""


def build_codegen_failure_trace(
    *,
    code: str,
    target_file: str,
    quality_report: Optional[Dict[str, Any]] = None,
    worker_status: str = "failure",
) -> Dict[str, Any]:
    qr = quality_report or {}
    body = code or ""
    return {
        "type": "codegen_failure_trace",
        "shippable": False,
        "target_file": target_file,
        "worker_status": worker_status,
        "failure_codes": list(qr.get("failure_codes") or []),
        "execution_outcome": str(qr.get("execution_outcome") or ""),
        "stderr_excerpt": _synthesize_excerpt(
            str(qr.get("stderr_excerpt") or ""), target_chars=2000
        ),
        "last_gate": last_failed_gate(qr),
        "quality_report": qr,
        "last_codegen_attempt": {
            "target_file": target_file,
            "code": body[:MAX_DEBUG_CODE_CHARS],
            "truncated": len(body) > MAX_DEBUG_CODE_CHARS,
            "code_length": len(body),
        },
    }
