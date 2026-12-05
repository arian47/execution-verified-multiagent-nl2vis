"""Per-stage code artifact registry for conversation-scoped revision tracking."""

from __future__ import annotations

import hashlib
import uuid
from typing import Any, Dict, List, Optional, Tuple

from tools.database import get_conversation_record, utc_now_iso

STAGES = ("probing", "metadata", "visualization", "chat")
PREVIEW_MAX = 240


def _preview(code: str, *, max_chars: int = PREVIEW_MAX) -> str:
    text = (code or "").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _code_hash(code: str) -> str:
    return hashlib.sha256((code or "").encode("utf-8")).hexdigest()[:16]


def infer_language(code: str, hint: str = "") -> str:
    hint_norm = (hint or "").strip().lower()
    if hint_norm in ("python", "javascript", "html", "js"):
        if hint_norm == "js":
            return "javascript"
        return hint_norm
    lower = (code or "").lower()
    if any(tok in lower for tok in ("import plotly", "import pandas", "matplotlib", "seaborn")):
        return "python"
    if "d3." in lower or "d3.select" in lower:
        return "javascript"
    if "<html" in lower or "<!doctype html" in lower:
        return "html"
    return "python"


def empty_registry() -> Dict[str, Any]:
    return {}


def load_artifacts_from_snapshot(snapshot: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(snapshot, dict):
        return empty_registry()
    artifacts = snapshot.get("code_artifacts")
    return dict(artifacts) if isinstance(artifacts, dict) else empty_registry()


def load_latest_artifacts(conversation_id: str) -> Dict[str, Any]:
    record = get_conversation_record(conversation_id)
    if not record:
        return empty_registry()
    return load_artifacts_from_snapshot(record.get("snapshot"))


def _stage_bucket(registry: Dict[str, Any], stage: str) -> Dict[str, Any]:
    bucket = registry.get(stage)
    if not isinstance(bucket, dict):
        bucket = {"latest_id": "", "latest_code": "", "history": []}
        registry[stage] = bucket
    bucket.setdefault("history", [])
    return bucket


def record_artifact(
    ctx,
    stage: str,
    code: str,
    *,
    source: str = "pipeline",
    language: str = "",
    skip_if_unchanged: bool = True,
) -> Optional[Dict[str, Any]]:
    """Append a revision for ``stage`` on ``ctx.code_artifacts``; return the new record."""
    stage_norm = (stage or "").strip().lower()
    if stage_norm not in STAGES:
        return None
    text = (code or "").strip()
    if not text:
        return None

    registry = getattr(ctx, "code_artifacts", None)
    if not isinstance(registry, dict):
        registry = empty_registry()
        ctx.code_artifacts = registry

    bucket = _stage_bucket(registry, stage_norm)
    if skip_if_unchanged and text == (bucket.get("latest_code") or "").strip():
        return None

    history = bucket.get("history") if isinstance(bucket.get("history"), list) else []
    revision = len(history) + 1
    parent_id = bucket.get("latest_id") or ""
    run_id = ""
    rec = getattr(ctx, "recorder", None)
    if rec is not None:
        run_id = str(getattr(rec, "run_id", "") or "")

    artifact = {
        "artifact_id": str(uuid.uuid4()),
        "stage": stage_norm,
        "language": infer_language(text, language),
        "code": text,
        "run_id": run_id,
        "revision": revision,
        "parent_artifact_id": parent_id or None,
        "source": source,
        "created_at": utc_now_iso(),
        "code_hash": _code_hash(text),
    }
    history.append({k: v for k, v in artifact.items() if k != "code"})
    bucket["history"] = history[-50:]
    bucket["latest_id"] = artifact["artifact_id"]
    bucket["latest_code"] = text
    emit_code_artifact_event(ctx, artifact)
    return artifact


def emit_code_artifact_event(ctx, artifact: Dict[str, Any]) -> None:
    send = getattr(ctx, "send_update", None)
    if not callable(send):
        return
    send(
        {
            "type": "code_artifact",
            "stage": artifact.get("stage"),
            "artifact_id": artifact.get("artifact_id"),
            "revision": artifact.get("revision"),
            "language": artifact.get("language"),
            "source": artifact.get("source"),
            "code_preview": _preview(str(artifact.get("code") or "")),
            "parent_artifact_id": artifact.get("parent_artifact_id"),
            "run_id": artifact.get("run_id"),
        }
    )


def latest_code_for_stage(registry: Dict[str, Any], stage: str) -> str:
    bucket = registry.get(stage) if isinstance(registry, dict) else None
    if not isinstance(bucket, dict):
        return ""
    return str(bucket.get("latest_code") or "").strip()


def artifacts_summary_for_classifier(registry: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not isinstance(registry, dict):
        return out
    for stage in STAGES:
        bucket = registry.get(stage)
        if not isinstance(bucket, dict):
            continue
        code = str(bucket.get("latest_code") or "").strip()
        if not code:
            continue
        history = bucket.get("history") if isinstance(bucket.get("history"), list) else []
        revision = len(history) or 1
        out.append(
            {
                "stage": stage,
                "revision": revision,
                "artifact_id": bucket.get("latest_id"),
                "preview": _preview(code, max_chars=120),
                "language": infer_language(code),
            }
        )
    return out


def resolve_edit_base(ctx, stage: str) -> Tuple[str, str]:
    """
    Resolve base code for an edit request.

    Prefer active editor content when it maps to the target stage; otherwise use
    the latest registry artifact for that stage.
    """
    stage_norm = (stage or "").strip().lower()
    editor_code = str(getattr(ctx, "editor_code", "") or "").strip()
    editor_stage = str(getattr(ctx, "editor_artifact_stage", "") or "").strip().lower()
    if editor_code and (not editor_stage or editor_stage == stage_norm):
        return editor_code, "editor"
    registry = getattr(ctx, "code_artifacts", None) or {}
    latest = latest_code_for_stage(registry, stage_norm)
    if latest:
        return latest, "pipeline"
    return "", ""


def restore_edit_context_from_snapshot(ctx, snapshot: Optional[Dict[str, Any]]) -> None:
    if not isinstance(snapshot, dict):
        return
    edit_ctx = snapshot.get("edit_context")
    if not isinstance(edit_ctx, dict):
        return
    if edit_ctx.get("intent") and not ctx.intent:
        ctx.intent = str(edit_ctx.get("intent"))
    if edit_ctx.get("generated_goal") and not ctx.generated_goal:
        gg = edit_ctx.get("generated_goal")
        ctx.generated_goal = dict(gg) if isinstance(gg, dict) else gg
    if edit_ctx.get("generated_goal_question") and not ctx.generated_goal_question:
        ctx.generated_goal_question = str(edit_ctx.get("generated_goal_question") or "")
    if edit_ctx.get("coding_instructions") and not ctx.coding_instructions:
        ctx.coding_instructions = str(edit_ctx.get("coding_instructions") or "")
    if edit_ctx.get("styling_instructions") and not ctx.styling_instructions:
        ctx.styling_instructions = str(edit_ctx.get("styling_instructions") or "")
    if edit_ctx.get("plan") and not ctx.plan:
        plan = edit_ctx.get("plan")
        ctx.plan = dict(plan) if isinstance(plan, dict) else {}
    if edit_ctx.get("style") and not ctx.style:
        style = edit_ctx.get("style")
        ctx.style = dict(style) if isinstance(style, dict) else {}
    if edit_ctx.get("use_viz_fastpath"):
        ctx.use_viz_fastpath = bool(edit_ctx.get("use_viz_fastpath"))
    probe_out = edit_ctx.get("probe_output")
    if probe_out and not ctx.probe_output:
        ctx.probe_output = dict(probe_out) if isinstance(probe_out, dict) else probe_out
    if edit_ctx.get("data_summary") and not ctx.data_summary:
        ds = edit_ctx.get("data_summary")
        ctx.data_summary = dict(ds) if isinstance(ds, dict) else ds
