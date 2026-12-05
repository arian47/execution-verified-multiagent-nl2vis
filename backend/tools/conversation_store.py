"""Conversation persistence helpers: snapshots, turn metadata, run hooks."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from agentic.core.helpers import build_pipeline_run_summary
from tools.code_artifacts import load_artifacts_from_snapshot
from pipeline_runs.config import run_file_path
from tools.database import (
    get_conversation_record,
    list_all_conversation_ids,
    upsert_conversation,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

TITLE_MAX = 80
PREVIEW_MAX = 200


def truncate_text(text: str, max_len: int) -> str:
    s = (text or "").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 1].rstrip() + "…"


def turn_text(turn: Dict[str, Any]) -> str:
    parts = turn.get("parts") or []
    return "\n".join(
        str(p.get("text") or "") for p in parts if isinstance(p, dict)
    ).strip()


def files_meta_for_turn(files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for f in files or []:
        if not isinstance(f, dict):
            continue
        name = str(f.get("name") or "").strip()
        if not name:
            continue
        meta: Dict[str, Any] = {"name": name}
        if f.get("on_disk"):
            meta["on_disk"] = True
            if f.get("size") is not None:
                meta["size"] = f.get("size")
        out.append(meta)
    return out


def derive_title_preview_from_history(history: List[Dict[str, Any]]) -> tuple[str, str]:
    title = ""
    preview = ""
    for turn in history or []:
        if not isinstance(turn, dict):
            continue
        text = turn_text(turn)
        if turn.get("role") == "user" and text and not title:
            title = truncate_text(text, TITLE_MAX)
        if turn.get("role") == "model" and text:
            preview = truncate_text(text, PREVIEW_MAX)
    return title, preview


def last_pipeline_run_id_from_history(history: List[Dict[str, Any]]) -> Optional[str]:
    run_id = None
    for turn in history or []:
        if not isinstance(turn, dict):
            continue
        rid = turn.get("pipeline_run_id") or turn.get("pipelineRunId")
        if rid:
            run_id = str(rid)
    return run_id


def build_turn_metadata(
    ctx,
    *,
    status: str,
    complete_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = complete_payload or {}
    pipeline_summary = payload.get("pipeline_summary")
    if not pipeline_summary:
        try:
            pipeline_summary = build_pipeline_run_summary(ctx)
        except Exception:
            pipeline_summary = {}

    viz_goal = ""
    if isinstance(pipeline_summary, dict):
        viz_goal = str(pipeline_summary.get("visualization_goal") or "")

    response_text = str(
        payload.get("response_text")
        or payload.get("error")
        or ""
    ).strip()
    code = payload.get("code")
    if code is None:
        code = payload.get("response_text") if ctx.intent != "chat" else None
    if code is None and ctx.current_code:
        code = ctx.current_code
    if code is None and ctx.chat_result:
        code = ctx.chat_result.get("code")

    code_artifacts = getattr(ctx, "code_artifacts", None) or {}
    meta = {
        "intent": getattr(ctx, "intent", None) or payload.get("intent"),
        "visualization_goal": viz_goal,
        "code": code if isinstance(code, str) else (str(code) if code else None),
        "response_text": response_text,
        "status": status,
        "codegen_failed": bool(payload.get("codegen_failed")),
    }
    if isinstance(code_artifacts, dict) and code_artifacts:
        meta["code_artifacts"] = code_artifacts
    return meta


def build_snapshot(
    ctx,
    *,
    status: str,
    complete_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = complete_payload or {}
    pipeline_summary = payload.get("pipeline_summary")
    if not pipeline_summary:
        try:
            pipeline_summary = build_pipeline_run_summary(ctx)
        except Exception:
            pipeline_summary = {}

    meta = build_turn_metadata(ctx, status=status, complete_payload=payload)
    run_id = None
    if ctx.recorder:
        run_id = ctx.recorder.run_id
    run_id = payload.get("run_id") or payload.get("pipeline_run_id") or run_id

    response_text = meta.get("response_text") or ""
    code = meta.get("code")

    code_artifacts = getattr(ctx, "code_artifacts", None) or {}
    edit_context = {
        "intent": getattr(ctx, "intent", None),
        "generated_goal_question": getattr(ctx, "generated_goal_question", "") or "",
        "generated_goal": getattr(ctx, "generated_goal", None),
        "coding_instructions": getattr(ctx, "coding_instructions", "") or "",
        "styling_instructions": getattr(ctx, "styling_instructions", "") or "",
        "plan": getattr(ctx, "plan", None) or {},
        "style": getattr(ctx, "style", None) or {},
        "use_viz_fastpath": bool(getattr(ctx, "use_viz_fastpath", False)),
        "probe_output": getattr(ctx, "probe_output", None),
        "data_summary": getattr(ctx, "data_summary", None),
    }

    snapshot = {
        "updated_at": utc_now_iso(),
        "run_id": run_id,
        "status": status,
        "intent": meta.get("intent"),
        "user_request": truncate_text(getattr(ctx, "user_request", "") or "", 500),
        "response_text": truncate_text(response_text, PREVIEW_MAX) if response_text else "",
        "code": code,
        "visualization_goal": meta.get("visualization_goal"),
        "programming_languages": payload.get("programming_languages"),
        "codegen_failed": meta.get("codegen_failed", False),
        "pipeline_summary": pipeline_summary if isinstance(pipeline_summary, dict) else {},
        "edit_context": edit_context,
    }
    if isinstance(code_artifacts, dict) and code_artifacts:
        snapshot["code_artifacts"] = code_artifacts
    return snapshot


def load_conversation_snapshot(conversation_id: str) -> Dict[str, Any]:
    record = get_conversation_record(conversation_id)
    if not record:
        return {}
    snapshot = record.get("snapshot")
    return dict(snapshot) if isinstance(snapshot, dict) else {}


def load_conversation_code_artifacts(conversation_id: str) -> Dict[str, Any]:
    return load_artifacts_from_snapshot(load_conversation_snapshot(conversation_id))


def stamp_user_turn(
    history: List[Dict[str, Any]],
    *,
    files: List[Dict[str, Any]],
    run_id: str,
    ts: Optional[str] = None,
) -> None:
    if not history:
        return
    turn = history[-1]
    if turn.get("role") != "user":
        return
    turn["ts"] = ts or utc_now_iso()
    turn["pipeline_run_id"] = run_id
    file_meta = files_meta_for_turn(files)
    if file_meta:
        turn["files"] = file_meta


def enrich_model_turn(
    turn: Dict[str, Any],
    *,
    metadata: Dict[str, Any],
    run_id: Optional[str] = None,
) -> None:
    turn["ts"] = utc_now_iso()
    if run_id:
        turn["pipeline_run_id"] = run_id
    turn["metadata"] = metadata
    code = metadata.get("code")
    if code and isinstance(code, str) and code.strip():
        turn.setdefault("parts", [{"text": code}])


def conversation_owned_by(conversation_id: str, user_id: Optional[str]) -> bool:
    """True when request may access conversation. NULL owner = shared/local."""
    record = get_conversation_record(conversation_id)
    if record is None:
        return False
    owner = record.get("user_id")
    if owner is None:
        return user_id is None
    return owner == user_id


def persist_conversation_at_run_start(ctx, user_id: Optional[str] = None) -> None:
    """Stamp user turn and save immediately so messages survive failures."""
    rec = ctx.recorder
    if rec is None:
        return
    stamp_user_turn(
        ctx.history,
        files=ctx.files,
        run_id=rec.run_id,
    )
    title, preview = derive_title_preview_from_history(ctx.history)
    upsert_conversation(
        ctx.conversation_id,
        ctx.history,
        user_id=user_id,
        title=title or None,
        preview=preview or None,
    )


def persist_conversation_after_run(
    ctx,
    *,
    user_id: Optional[str] = None,
    status: str,
    complete_payload: Optional[Dict[str, Any]] = None,
) -> None:
    """Update conversation snapshot and history after a pipeline run ends."""
    snapshot = build_snapshot(ctx, status=status, complete_payload=complete_payload)
    title, preview = derive_title_preview_from_history(ctx.history)

    if not preview:
        preview = truncate_text(
            snapshot.get("response_text") or snapshot.get("visualization_goal") or "",
            PREVIEW_MAX,
        )

    last_model = None
    for turn in reversed(ctx.history or []):
        if isinstance(turn, dict) and turn.get("role") == "model":
            last_model = turn
            break

    meta = build_turn_metadata(ctx, status=status, complete_payload=complete_payload)
    run_id = snapshot.get("run_id")

    if last_model is not None:
        enrich_model_turn(last_model, metadata=meta, run_id=run_id)
    elif status == "failed" and complete_payload:
        err_text = str(complete_payload.get("error") or "Pipeline failed.")
        ctx.history.append(
            {
                "role": "model",
                "parts": [{"text": err_text}],
                "ts": utc_now_iso(),
                "pipeline_run_id": run_id,
                "metadata": meta,
            }
        )

    upsert_conversation(
        ctx.conversation_id,
        ctx.history,
        user_id=user_id,
        title=title or None,
        preview=preview or None,
        last_run_id=run_id,
        last_intent=snapshot.get("intent"),
        snapshot=snapshot,
    )


def _snapshot_from_run_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    final = doc.get("final") or {}
    meta = doc.get("meta") or {}
    summary = meta.get("summary") or {}
    result = summary.get("result") if isinstance(summary, dict) else {}
    if not isinstance(result, dict):
        result = {}
    return {
        "updated_at": doc.get("updated_at") or utc_now_iso(),
        "run_id": doc.get("run_id"),
        "status": doc.get("status") or "complete",
        "intent": doc.get("intent"),
        "user_request": truncate_text(
            (doc.get("request") or {}).get("user_request") or "", 500
        ),
        "response_text": truncate_text(
            str(final.get("response_text") or final.get("error") or ""), PREVIEW_MAX
        ),
        "code": final.get("code") or final.get("response_text"),
        "visualization_goal": (
            (final.get("pipeline_summary") or {}).get("visualization_goal")
            if isinstance(final.get("pipeline_summary"), dict)
            else None
        ),
        "codegen_failed": bool(final.get("codegen_failed")),
    }


def backfill_conversation_metadata() -> int:
    """Best-effort backfill for legacy rows missing title/preview/snapshot."""
    updated = 0
    for conv_id in list_all_conversation_ids():
        record = get_conversation_record(conv_id)
        if record is None:
            continue
        history = record.get("history") or []
        title = record.get("title")
        preview = record.get("preview")
        last_run_id = record.get("last_run_id")
        snapshot = record.get("snapshot") or {}

        derived_title, derived_preview = derive_title_preview_from_history(history)
        if not title:
            title = derived_title
        if not preview:
            preview = derived_preview
        if not last_run_id:
            last_run_id = last_pipeline_run_id_from_history(history)

        if not snapshot and last_run_id:
            path = run_file_path(conv_id, last_run_id)
            if path.is_file():
                try:
                    with path.open(encoding="utf-8") as f:
                        doc = json.load(f)
                    if isinstance(doc, dict):
                        snapshot = _snapshot_from_run_doc(doc)
                except Exception as e:
                    logger.debug("Backfill snapshot skip %s: %s", conv_id, e)

        needs_update = (
            (title and title != record.get("title"))
            or (preview and preview != record.get("preview"))
            or (last_run_id and last_run_id != record.get("last_run_id"))
            or (snapshot and snapshot != record.get("snapshot"))
        )
        if not needs_update:
            continue

        upsert_conversation(
            conv_id,
            history,
            user_id=record.get("user_id"),
            title=title or None,
            preview=preview or None,
            last_run_id=last_run_id,
            last_intent=snapshot.get("intent") if snapshot else record.get("last_intent"),
            snapshot=snapshot if snapshot else None,
        )
        updated += 1

    if updated:
        logger.info("Backfilled metadata for %d conversation(s)", updated)
    return updated
