"""Compact run-summary builders for pipeline runs."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional
import ast
import re


_STAGE_HINTS = (
    ("routing", "router"),
    ("initializing", "init"),
    ("generating response", "chat"),
    ("summarizing dataset", "probing"),
    ("custom metadata probing", "probing"),
    ("extracting metadata", "metadata"),
    ("generating visualization goal", "metadata"),
    ("strategizing architecture", "planner"),
    ("defining visual styles", "stylist"),
    ("writing & validating code", "codegen"),
    ("code generation complete", "codegen"),
)


def detect_stage_from_event(event: Dict[str, Any]) -> Optional[str]:
    payload = (event.get("payload") or {}) if isinstance(event, dict) else {}
    stage = payload.get("stage")
    if isinstance(stage, str) and stage:
        return stage
    status = str((event.get("status") or payload.get("status") or "")).lower()
    for hint, stage_name in _STAGE_HINTS:
        if hint in status:
            return stage_name
    return None


def classify_no_code_reason(doc: Dict[str, Any], summary: Dict[str, Any]) -> str:
    status = str(doc.get("status") or "")
    final = doc.get("final") or {}
    output_kind = summary.get("result", {}).get("output_kind")
    code_quality = summary.get("result", {}).get("code_quality")
    if output_kind == "code" and code_quality == "valid":
        return "none"
    if output_kind == "code" and code_quality in {"partial", "irrelevant"}:
        return "partial_or_irrelevant_output"
    if status == "failed":
        err = str(final.get("error") or "").lower()
        if "modulenotfounderror" in err or "importerror" in err:
            return "dependency_or_import_failure"
        if "filenotfounderror" in err:
            return "missing_data_file"
        return "runtime_failure"
    stages = summary.get("stages") or []
    stage_names = [s.get("stage") for s in stages if isinstance(s, dict)]
    if "chat" in stage_names:
        return "chat_path_no_code_expected"
    if "codegen" not in stage_names:
        if "planner" not in stage_names:
            return "stopped_before_planner"
        if "stylist" not in stage_names:
            return "stopped_before_stylist"
        return "stopped_before_codegen"
    if not str((final.get("response_text") or "")).strip():
        return "empty_codegen_output"
    return "unknown"


def _strip_fences(text: str) -> str:
    if not text:
        return ""
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].strip().startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text.strip()


def _extract_candidate_code(final: Dict[str, Any]) -> str:
    code = str(final.get("code") or "").strip()
    if code:
        return _strip_fences(code)
    response_text = str(final.get("response_text") or "")
    fenced = re.findall(r"```(?:python|py|javascript|js|html)?\s*([\s\S]*?)```", response_text, flags=re.IGNORECASE)
    if fenced:
        return _strip_fences(fenced[-1])
    low = response_text.lower()
    codeish = any(tok in low for tok in ("import ", "def ", "class ", "plt.", "sns.", "fig.", "<html", "function "))
    if codeish:
        return _strip_fences(response_text)
    return ""


def _harness_quality_from_events(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Last codegen harness diagnostic payload (if any)."""
    meta: Dict[str, Any] = {}
    for ev in events:
        if not isinstance(ev, dict):
            continue
        if ev.get("kind") != "codegen_diagnostic":
            continue
        payload = ev.get("payload") or {}
        if isinstance(payload.get("codegen_quality"), dict):
            meta = payload["codegen_quality"]
        if payload.get("shippable") is True:
            meta["shippable"] = True
        if payload.get("failure_codes"):
            meta["failure_codes"] = payload["failure_codes"]
        if payload.get("execution_outcome"):
            meta["execution_outcome"] = payload["execution_outcome"]
        if payload.get("codegen_gate_failed"):
            meta["last_gate_failed"] = payload["codegen_gate_failed"]
    return meta


def _assess_code_quality(candidate: str) -> str:
    text = (candidate or "").strip()
    if not text:
        return "none"
    non_comment = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(non_comment) < 2:
        return "partial"
    import_only = all(
        ln.strip().startswith("import ") or ln.strip().startswith("from ")
        for ln in non_comment
    )
    if import_only:
        return "partial"
    try:
        ast.parse(text)
        return "valid"
    except SyntaxError:
        # Not valid python; could still be js/html, detect minimal structure.
        low = text.lower()
        if "<html" in low or ("function" in low and "{" in low and "}" in low):
            return "valid"
        return "partial"
    except Exception:
        return "partial"


def deterministic_run_summary(doc: Dict[str, Any], *, thought_char_budget: int = 4000) -> Dict[str, Any]:
    events: List[Dict[str, Any]] = doc.get("events") or []
    final = doc.get("final") or {}

    stage_counts: Dict[str, int] = defaultdict(int)
    stage_last_seq: Dict[str, int] = {}
    stage_first_seq: Dict[str, int] = {}
    thought_by_agent: Dict[str, str] = defaultdict(str)
    diagnostics: List[str] = []

    consumed = 0
    for ev in events:
        if not isinstance(ev, dict):
            continue
        stage = detect_stage_from_event(ev)
        if stage:
            stage_counts[stage] += 1
            seq = int(ev.get("seq") or 0)
            if stage not in stage_first_seq:
                stage_first_seq[stage] = seq
            stage_last_seq[stage] = seq

        if ev.get("kind") == "thought":
            if consumed >= thought_char_budget:
                continue
            chunk = str(ev.get("chunk") or "")
            if not chunk.strip():
                continue
            left = max(0, thought_char_budget - consumed)
            clipped = chunk[:left]
            agent = str(ev.get("agent") or "unknown")
            thought_by_agent[agent] += clipped
            consumed += len(clipped)

        if ev.get("kind") == "codegen_diagnostic":
            payload = ev.get("payload") or {}
            note = payload.get("error") or payload.get("feedback") or payload.get("mismatch_category")
            if note:
                diagnostics.append(str(note))

    harness_meta = _harness_quality_from_events(events)

    response_text = str(final.get("response_text") or "")
    candidate_code = _extract_candidate_code(final)
    code_quality = _assess_code_quality(candidate_code)
    if code_quality in {"valid", "partial"}:
        output_kind = "code"
    elif candidate_code.strip():
        output_kind = "chat"
    elif response_text.strip():
        output_kind = "chat"
    else:
        output_kind = "none"

    stages = []
    for stage_name in sorted(stage_counts.keys(), key=lambda s: stage_first_seq.get(s, 0)):
        stages.append(
            {
                "stage": stage_name,
                "event_count": stage_counts[stage_name],
                "first_seq": stage_first_seq.get(stage_name, 0),
                "last_seq": stage_last_seq.get(stage_name, 0),
            }
        )

    codegen_status = str(final.get("codegen_status") or "")
    codegen_shippable = codegen_status in ("success", "fallback_success") or bool(
        harness_meta.get("shippable")
    )

    if codegen_shippable or harness_meta.get("shippable"):
        code_quality = "valid"
        output_kind = "code" if candidate_code.strip() else output_kind
    elif harness_meta.get("failure_codes") and not candidate_code.strip():
        code_quality = "none"
    elif harness_meta.get("failure_codes") and candidate_code.strip():
        code_quality = "partial"

    summary: Dict[str, Any] = {
        "intent": doc.get("intent"),
        "path": doc.get("path"),
        "status": doc.get("status"),
        "created_at": doc.get("created_at"),
        "updated_at": doc.get("updated_at"),
        "event_count": len(events),
        "stages": stages,
        "result": {
            "output_kind": output_kind,
            "has_code": output_kind == "code" and code_quality == "valid",
            "has_chat": output_kind == "chat",
            "code_quality": code_quality,
            "response_chars": len(response_text),
            "code_chars": len(candidate_code),
            "error": str(final.get("error") or "")[:2000],
            "codegen_status": codegen_status,
            "codegen_shippable": codegen_shippable,
            "codegen_failure_codes": harness_meta.get("failure_codes") or [],
            "execution_outcome": harness_meta.get("execution_outcome"),
        },
        "cot_by_agent_compact": {k: v for k, v in thought_by_agent.items() if v.strip()},
        "diagnostics_highlights": diagnostics[:5],
        "failure_stage": harness_meta.get("last_gate_failed")
        or (stages[-1]["stage"] if stages else None),
        "harness": harness_meta,
    }
    summary["no_code_reason"] = classify_no_code_reason(doc, summary)
    return summary
