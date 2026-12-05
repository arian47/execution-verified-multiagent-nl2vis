"""Pipeline run summary builders and metadata compaction."""

from __future__ import annotations

import ast
import re
from typing import Any, Dict

from agentic.core.helpers.goal_text import resolve_visualization_goal_display
from agentic.core.config import use_custom_dataset_grounding

# Keys occasionally present in legacy persisted `data_summary` payloads.
_LEGACY_DATA_SUMMARY_KEYS = frozenset({"probing", "knowledge_base"})


def _fit_text(text: str, *, target_chars: int, purpose: str) -> str:
    from agent_framework.quality.context_budget import synthesize_text_sync

    return synthesize_text_sync(text or "", purpose=purpose, target_chars=target_chars)


def _fit_code(source: str, *, target_chars: int, purpose: str) -> str:
    from agent_framework.quality.context_budget import synthesize_code_sync

    return synthesize_code_sync(source or "", purpose=purpose, target_chars=target_chars)


def _plain_excerpt_preview(text: str, *, max_chars: int = 200) -> str:
    lines = []
    for line in (text or "").splitlines():
        stripped = re.sub(r"^#+\s*", "", line.strip())
        if stripped:
            lines.append(stripped)
    joined = " ".join(lines).strip()
    return _fit_code(joined, target_chars=max_chars, purpose="pipeline summary code preview")


def _script_is_valid_python(code: str) -> bool:
    text = (code or "").strip()
    if not text:
        return False
    try:
        ast.parse(text, mode="exec")
    except SyntaxError:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return bool(lines)


def pipeline_metadata_extraction_block(data_summary: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in (data_summary or {}).items() if k not in _LEGACY_DATA_SUMMARY_KEYS}


def _compact_metadata_for_summary(data_summary: Dict[str, Any] | None) -> Dict[str, Any]:
    ds = data_summary or {}
    if not ds:
        return {}
    payload = ds.get("payload") if isinstance(ds.get("payload"), dict) else {}
    nested_meta = ds.get("metadata") if isinstance(ds.get("metadata"), dict) else {}
    if not nested_meta and isinstance(payload.get("metadata"), dict):
        nested_meta = payload["metadata"]
    criteria = ds.get("criteria") if isinstance(ds.get("criteria"), dict) else {}
    if not criteria and isinstance(payload.get("criteria"), dict):
        criteria = payload["criteria"]
    field_names = ds.get("field_names") if isinstance(ds.get("field_names"), list) else []
    if not field_names and isinstance(nested_meta.get("field_names"), list):
        field_names = nested_meta["field_names"]
    fields = ds.get("fields") if isinstance(ds.get("fields"), list) else []
    if not fields and isinstance(nested_meta.get("fields"), list):
        fields = nested_meta["fields"]
    if not field_names and fields:
        field_names = [
            str(f.get("column"))
            for f in fields
            if isinstance(f, dict) and f.get("column")
        ]
    reasoning = _fit_text(
        str(ds.get("reasoning") or payload.get("reasoning") or ""),
        target_chars=600,
        purpose="metadata reasoning preview",
    )
    file_name = (
        ds.get("file_name")
        or nested_meta.get("file_name")
        or (ds.get("probing") or {}).get("file_name")
    )
    num_rows = ds.get("num_rows")
    if num_rows is None:
        num_rows = nested_meta.get("num_rows")
    num_columns = ds.get("num_columns")
    if num_columns is None:
        num_columns = nested_meta.get("num_columns")
    ds_probing = ds.get("probing") if isinstance(ds.get("probing"), dict) else {}
    payload_probing = payload.get("probing") if isinstance(payload.get("probing"), dict) else {}
    probing_error = _fit_text(
        str(
            ds_probing.get("error")
            or payload_probing.get("error")
            or ds.get("error")
            or payload.get("error")
            or ""
        ),
        target_chars=400,
        purpose="metadata probing error",
    )
    status = ds.get("status")
    failure_reason = None
    if status == "fallback" or probing_error:
        parts = []
        if probing_error:
            parts.append(probing_error)
        if ds.get("error") and str(ds.get("error")) not in parts:
            parts.append(str(ds.get("error")))
        failure_reason = "; ".join(p for p in parts if p) or "Metadata extraction fell back to defaults."
    empty = (num_rows in (0, None) and num_columns in (0, None) and not field_names)
    return {
        "file_name": file_name,
        "num_rows": num_rows,
        "num_columns": num_columns,
        "field_names": field_names[:24],
        "field_count": len(field_names),
        "dataset_description": _fit_text(
            str(ds.get("dataset_description") or nested_meta.get("dataset_description") or ""),
            target_chars=400,
            purpose="dataset description preview",
        ),
        "reasoning_preview": reasoning,
        "criteria": {k: v for k, v in list(criteria.items())[:8]},
        "status": status,
        "error": probing_error or None,
        "failure_reason": failure_reason,
        "empty": bool(empty and (status == "fallback" or probing_error)),
    }


def _merge_probing_blocks(*blocks: Dict[str, Any] | None) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for block in blocks:
        if not isinstance(block, dict):
            continue
        for key, value in block.items():
            if value in (None, "", [], {}):
                continue
            if key not in merged or merged[key] in (None, "", [], {}):
                merged[key] = value
    return merged


def _compact_probing_for_summary(
    probe_output: Dict[str, Any] | None,
    *,
    metadata_path: str,
    data_summary: Dict[str, Any] | None = None,
    max_code_chars: int = 8000,
) -> Dict[str, Any]:
    probe_output = probe_output or {}
    ds = data_summary or {}
    ds_probing = ds.get("probing") if isinstance(ds.get("probing"), dict) else {}
    probing = _merge_probing_blocks(
        probe_output.get("probing") if isinstance(probe_output, dict) else None,
        ds_probing,
    )
    code = str(probing.get("extraction_code") or "").strip()
    script_valid = _script_is_valid_python(code) if code else False
    out: Dict[str, Any] = {
        "metadata_path": metadata_path,
        "codegen_path": probing.get("codegen_path") or "probing_worker",
        "codegen_status": probing.get("codegen_status"),
        "last_error": _fit_text(
            str(probing.get("last_error") or probing.get("error") or ""),
            target_chars=500,
            purpose="probing last error",
        )
        or None,
        "goal_reasoning": _fit_text(
            str(probing.get("goal_reasoning") or ""),
            target_chars=500,
            purpose="probing goal reasoning",
        )
        or None,
        "interpreted_visualization_goal": _fit_text(
            str(probing.get("interpreted_visualization_goal") or ""),
            target_chars=500,
            purpose="interpreted visualization goal",
        ),
        "goal_confidence": probing.get("goal_confidence"),
        "user_goal_explicit": probing.get("user_goal_explicit"),
        "skipped": probing.get("skipped"),
        "error": probing.get("error"),
        "script_valid": script_valid,
    }
    if code:
        out["extraction_code"] = _fit_code(
            code,
            target_chars=max_code_chars,
            purpose="metadata extraction script",
        )
        out["extraction_code_truncated"] = len(code) > max_code_chars
        out["extraction_code_length"] = len(code)
    elif out.get("last_error") or out.get("error"):
        out["script_valid"] = False
    return out


def _resolve_metadata_path(ctx) -> str:
    intent = str(getattr(ctx, "intent", "") or "")
    probe_output = getattr(ctx, "probe_output", None) or {}
    probing = probe_output.get("probing") if isinstance(probe_output, dict) else {}
    if isinstance(probing, dict):
        path = str(probing.get("metadata_path") or "").strip()
        if path:
            return path
        if str(probing.get("extraction_code") or "").strip():
            return "custom_probing"
    if intent in ("dataset_with_goal", "dataset_explore"):
        if use_custom_dataset_grounding(intent):
            return "custom_probing"
        return "lida_summarizer"
    return "none"


def build_pipeline_run_summary(ctx) -> Dict[str, Any]:
    """Structured run context for GUI pipeline summary and persisted run traces."""
    probe_output = getattr(ctx, "probe_output", None) or {}
    metadata_path = _resolve_metadata_path(ctx)

    intent = str(getattr(ctx, "intent", "") or "")
    effective_request = str(getattr(ctx, "effective_request", "") or "").strip()
    visualization_goal = resolve_visualization_goal_display(
        intent=intent,
        generated_goal=getattr(ctx, "generated_goal", None),
        probe_output=probe_output if isinstance(probe_output, dict) else None,
        effective_request=effective_request,
        user_request=str(getattr(ctx, "user_request", "") or ""),
    )

    summary: Dict[str, Any] = {
        "intent": getattr(ctx, "intent", None),
        "metadata_path": metadata_path,
        "effective_request": _fit_text(
            effective_request, target_chars=500, purpose="pipeline effective request"
        ),
        "visualization_goal": visualization_goal,
        "viz_fastpath": bool(getattr(ctx, "use_viz_fastpath", False)),
    }

    data_summary = getattr(ctx, "data_summary", None)
    if intent in ("dataset_with_goal", "dataset_explore"):
        summary["probing"] = _compact_probing_for_summary(
            probe_output,
            metadata_path=metadata_path,
            data_summary=data_summary if isinstance(data_summary, dict) else None,
        )
        summary["metadata_extraction"] = _compact_metadata_for_summary(
            data_summary if isinstance(data_summary, dict) else None
        )
    elif data_summary:
        summary["metadata_extraction"] = _compact_metadata_for_summary(
            data_summary if isinstance(data_summary, dict) else None
        )

    code_artifacts = getattr(ctx, "code_artifacts", None) or {}
    if isinstance(code_artifacts, dict) and code_artifacts:
        compact_artifacts: Dict[str, Any] = {}
        for stage, bucket in code_artifacts.items():
            if not isinstance(bucket, dict):
                continue
            history = bucket.get("history") if isinstance(bucket.get("history"), list) else []
            compact_artifacts[stage] = {
                "latest_id": bucket.get("latest_id"),
                "revision": len(history),
                "language": (history[-1].get("language") if history else None),
                "source": (history[-1].get("source") if history else None),
                "code_preview": _plain_excerpt_preview(str(bucket.get("latest_code") or ""), max_chars=160),
            }
        summary["code_artifacts"] = compact_artifacts

    return summary
