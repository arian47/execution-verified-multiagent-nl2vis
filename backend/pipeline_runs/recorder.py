"""Records NDJSON stream events into a pipeline run document."""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional

from agentic.core.config import get_agent_config
from llm_providers.routing import invoke_llm_sync
from pipeline_runs.models import (
    EventKind,
    PipelineRunDocument,
    PipelineRunEvent,
    RunPath,
    RunRequestMeta,
    files_meta_from_uploads,
    utc_now_iso,
)
from pipeline_runs.store import save_run_document
from pipeline_runs.summary import deterministic_run_summary

logger = logging.getLogger(__name__)


def _build_summary_prompt(summary: Dict[str, Any]) -> str:
    return (
        "You are summarizing a pipeline run trace for debugging and evaluation.\n"
        "Return ONLY compact JSON with keys: core_info, likely_issues, no_code_explanation.\n"
        "- core_info: one short paragraph.\n"
        "- likely_issues: array of max 4 bullet-like strings.\n"
        "- no_code_explanation: one sentence if no code was produced, else empty string.\n\n"
        f"RunSummaryInput:\n{summary}"
    )


def _llm_compact_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    try:
        cfg = get_agent_config("summarizer")
        result = invoke_llm_sync(
            agent_name="summarizer",
            prompt=_build_summary_prompt(summary),
            conversation_history=[],
        )
        raw = (result or {}).get("response_text") or ""
        usage = (result or {}).get("usage_metadata") or {}
        return {
            "provider": cfg.get("provider"),
            "model": cfg.get("model"),
            "text": str(raw).strip()[:8000],
            "usage": usage,
        }
    except Exception as exc:
        return {"error": f"llm_summary_failed: {exc}"}


def _kind_from_ndjson(payload: Dict[str, Any]) -> Optional[EventKind]:
    if payload.get("type") == "thought":
        return "thought"
    if payload.get("type") == "telemetry":
        return "telemetry"
    if payload.get("type") == "codegen_diagnostic":
        return "codegen_diagnostic"
    status = payload.get("status")
    if status == "complete":
        return "complete"
    if status == "failed":
        return "failed"
    if status is not None:
        return "status"
    return None


def _event_from_ndjson(seq: int, payload: Dict[str, Any]) -> Optional[PipelineRunEvent]:
    kind = _kind_from_ndjson(payload)
    if kind is None:
        return None
    ts = utc_now_iso()
    agent = payload.get("agent")
    if kind == "thought":
        chunk = str(payload.get("chunk") or "")
        if len(chunk) > 1200:
            chunk = chunk[:1200] + "\n...[truncated]"
        return PipelineRunEvent(
            seq=seq,
            ts=ts,
            kind=kind,
            agent=agent,
            chunk=chunk,
            payload={k: v for k, v in payload.items() if k not in ("type", "agent", "chunk")},
        )
    if kind == "status":
        return PipelineRunEvent(
            seq=seq,
            ts=ts,
            kind=kind,
            agent=agent,
            status=str(payload.get("status") or ""),
            payload={k: v for k, v in payload.items() if k not in ("status", "agent")},
        )
    if kind in ("complete", "failed"):
        return PipelineRunEvent(
            seq=seq,
            ts=ts,
            kind=kind,
            payload=dict(payload),
        )
    return PipelineRunEvent(
        seq=seq,
        ts=ts,
        kind=kind,
        agent=agent,
        payload=dict(payload),
    )


class RunRecorder:
    """Thread-safe append-only recorder for one pipeline run."""

    def __init__(self, doc: PipelineRunDocument):
        self._doc = doc
        self._lock = threading.Lock()
        self._seq = 0

    @property
    def run_id(self) -> str:
        return self._doc.run_id

    @property
    def conversation_id(self) -> str:
        return self._doc.conversation_id

    @classmethod
    def start(
        cls,
        *,
        run_id: str,
        conversation_id: str,
        user_request: str,
        files: List[Dict[str, Any]],
        path: RunPath = "GUI",
    ) -> "RunRecorder":
        now = utc_now_iso()
        doc = PipelineRunDocument(
            run_id=run_id,
            conversation_id=conversation_id,
            path=path,
            created_at=now,
            updated_at=now,
            status="running",
            request=RunRequestMeta(
                user_request=(user_request or "").strip(),
                files=files_meta_from_uploads(files),
            ),
        )
        rec = cls(doc)
        rec._persist()
        return rec

    def set_intent(self, intent: Optional[str]) -> None:
        with self._lock:
            self._doc.intent = intent
            self._doc.updated_at = utc_now_iso()
            self._persist_unlocked()

    def append_ndjson(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            ev = _event_from_ndjson(self._seq, payload)
            if ev is not None:
                self._doc.events.append(ev)
            self._doc.updated_at = utc_now_iso()
            status = payload.get("status")
            if status == "complete":
                self._doc.status = "complete"
                self._doc.final = {
                    k: v for k, v in payload.items() if k != "status"
                }
                self._refresh_summary_unlocked()
            elif status == "failed":
                self._doc.status = "failed"
                self._doc.final = dict(payload)
                self._refresh_summary_unlocked()
            self._persist_unlocked()

    def finalize_failed(self, error: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "status": "failed",
            "error": error,
            "run_id": self._doc.run_id,
            "conversation_id": self._doc.conversation_id,
        }
        if extra:
            payload.update(extra)
        with self._lock:
            self._seq += 1
            ev = _event_from_ndjson(self._seq, payload)
            if ev is not None:
                self._doc.events.append(ev)
            self._doc.status = "failed"
            self._doc.final = dict(payload)
            self._refresh_summary_unlocked()
            self._doc.updated_at = utc_now_iso()
            self._persist_unlocked()
        return payload

    def enrich_complete_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(payload)
        out["run_id"] = self._doc.run_id
        return out

    def _persist(self) -> None:
        with self._lock:
            self._persist_unlocked()

    def _persist_unlocked(self) -> None:
        try:
            save_run_document(self._doc)
        except Exception as e:
            logger.error("Failed to persist pipeline run %s: %s", self._doc.run_id, e)

    def _compute_codegen_outcome(self) -> Dict[str, Any]:
        """
        Derive a positive codegen success flag and iterations-to-pass for evaluation.

        Tracks first-pass success rate and regeneration count (iterations-to-pass)
        so KB-on vs KB-off ablation can compare reliability, not just a binary
        "did code appear".
        """
        final = self._doc.final or {}
        status = final.get("codegen_status")
        regen = final.get("regeneration_count")
        if status is None or regen is None:
            for ev in reversed(self._doc.events):
                payload = ev.payload or {}
                if regen is None and "regeneration_count" in payload:
                    regen = payload.get("regeneration_count")
                if status is None and payload.get("codegen_succeeded"):
                    status = "success"
                if status is None and payload.get("codegen_status"):
                    status = payload.get("codegen_status")
                if status is not None and regen is not None:
                    break
        if status is not None:
            success = status == "success"
        else:
            success = bool(final.get("response_text")) and not final.get("codegen_failed")
        try:
            regen_int = int(regen) if regen is not None else 0
        except (TypeError, ValueError):
            regen_int = 0
        return {
            "success": bool(success),
            "regeneration_count": regen_int,
            "first_pass_success": bool(success) and regen_int == 0,
            "failure_codes": list(final.get("failure_codes") or []),
            "last_gate": final.get("last_gate") or "",
        }

    def _refresh_summary_unlocked(self) -> None:
        doc_dict = self._doc.model_dump(mode="json")
        summary = deterministic_run_summary(doc_dict)
        llm_summary = _llm_compact_summary(summary)
        meta = dict(self._doc.meta or {})
        meta["summary"] = summary
        meta["llm_summary"] = llm_summary
        meta["codegen_outcome"] = self._compute_codegen_outcome()
        self._doc.meta = meta
