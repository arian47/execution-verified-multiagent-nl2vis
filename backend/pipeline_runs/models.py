"""Pydantic models for pipeline run trace documents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

RunPath = Literal["GUI", "MANUAL"]
RunStatus = Literal["running", "complete", "failed"]
EventKind = Literal[
    "status",
    "thought",
    "telemetry",
    "codegen_diagnostic",
    "complete",
    "failed",
]


class RunFileMeta(BaseModel):
    name: str = ""
    size_bytes: int = 0


class RunRequestMeta(BaseModel):
    user_request: str = ""
    files: List[RunFileMeta] = Field(default_factory=list)


class PipelineRunEvent(BaseModel):
    seq: int
    ts: str
    kind: EventKind
    agent: Optional[str] = None
    status: Optional[str] = None
    chunk: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)


class PipelineRunDocument(BaseModel):
    run_id: str
    conversation_id: str
    path: RunPath = "GUI"
    created_at: str
    updated_at: str
    status: RunStatus = "running"
    request: RunRequestMeta = Field(default_factory=RunRequestMeta)
    intent: Optional[str] = None
    events: List[PipelineRunEvent] = Field(default_factory=list)
    final: Dict[str, Any] = Field(default_factory=dict)
    meta: Dict[str, Any] = Field(default_factory=lambda: {"schema_version": 1})

    model_config = {"extra": "ignore"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def files_meta_from_uploads(files: List[Dict[str, Any]]) -> List[RunFileMeta]:
    out: List[RunFileMeta] = []
    for f in files or []:
        if not isinstance(f, dict):
            continue
        name = str(f.get("name") or "").strip()
        content = f.get("content")
        size = len(content) if isinstance(content, str) else 0
        if name or size:
            out.append(RunFileMeta(name=name or "unknown", size_bytes=size))
    return out
