"""Load/save/patch pipeline run JSON documents on disk."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline_runs import db as run_db
from pipeline_runs.config import ensure_pipeline_runs_layout, run_file_path
from pipeline_runs.models import PipelineRunDocument

logger = logging.getLogger(__name__)


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        suffix=".json.tmp",
        dir=str(path.parent),
        prefix=f".{path.stem}-",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def file_relpath(conversation_id: str, run_id: str) -> str:
    return f"{conversation_id}/{run_id}.json"


def save_run_document(doc: PipelineRunDocument) -> Path:
    ensure_pipeline_runs_layout()
    path = run_file_path(doc.conversation_id, doc.run_id)
    payload = doc.model_dump(mode="json")
    _atomic_write_json(path, payload)
    rel = file_relpath(doc.conversation_id, doc.run_id)
    run_db.upsert_run_index(
        run_id=doc.run_id,
        conversation_id=doc.conversation_id,
        path=doc.path,
        status=doc.status,
        intent=doc.intent,
        file_relpath=rel,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )
    return path


def get_run(run_id: str) -> Optional[Dict[str, Any]]:
    row = run_db.get_run_index(run_id)
    if not row:
        return None
    path = run_file_path(row["conversation_id"], run_id)
    if not path.is_file():
        logger.warning("Pipeline run file missing for %s: %s", run_id, path)
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def list_runs(
    *,
    conversation_id: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    return run_db.list_run_index(conversation_id=conversation_id, limit=limit)


def _deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, val in patch.items():
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(val, dict)
        ):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def patch_run(run_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    current = get_run(run_id)
    if current is None:
        return None

    if "events" in patch and isinstance(patch["events"], list):
        existing = current.get("events") or []
        merged_events = list(existing)
        for ev in patch["events"]:
            if isinstance(ev, dict):
                merged_events.append(ev)
        current["events"] = merged_events
        patch = {k: v for k, v in patch.items() if k != "events"}

    if patch:
        current = _deep_merge(current, patch)

    doc = PipelineRunDocument.model_validate(current)
    save_run_document(doc)
    return doc.model_dump(mode="json")
