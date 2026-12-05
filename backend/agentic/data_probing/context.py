"""Shared helpers for custom metadata probing (no knowledge base)."""

from __future__ import annotations

import os
from typing import Any, Dict, List

from agent_framework.utils.data_files import is_named_file


def filter_data_files(files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Uploaded data files with inline content or on-disk uploads (matches LIDA summarizer)."""
    out: List[Dict[str, Any]] = []
    for f in files or []:
        if not isinstance(f, dict):
            continue
        if not is_named_file(str(f.get("name", ""))):
            continue
        if f.get("on_disk") or "content" in f:
            out.append(f)
    return out


def load_file_content(file_info: Dict[str, Any]) -> tuple[str, str]:
    """Return (file_name, content) from inline payload or uploads directory."""
    file_name = str(file_info.get("name", "unknown"))
    if file_info.get("on_disk"):
        from execution.sandbox import get_data_dir

        path = os.path.join(get_data_dir(), os.path.basename(file_name))
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return file_name, fh.read()
    return file_name, str(file_info.get("content", ""))


def probing_telemetry_fields(
    goal_state: Dict[str, Any],
    *,
    extraction_code: str = "",
    error: str = "",
    skipped: bool = False,
    codegen_status: str = "success",
    rag_snippet_count: int = 0,
) -> Dict[str, Any]:
    return {
        "user_goal_explicit": goal_state.get("user_goal_explicit"),
        "interpreted_visualization_goal": goal_state.get("interpreted_goal"),
        "goal_confidence": goal_state.get("confidence"),
        "goal_reasoning": goal_state.get("reasoning"),
        "extraction_code": (extraction_code or "")[:50000],
        "skipped": skipped,
        "error": error or None,
        "last_error": error or None,
        "codegen_path": "custom_data_probing",
        "codegen_status": codegen_status,
        "metadata_path": "custom_probing",
        "rag_snippet_count": rag_snippet_count,
    }


def default_metadata_summary(
    *,
    file_name: str,
    goal_state: Dict[str, Any],
    error: str,
    extraction_code: str = "",
    rag_snippet_count: int = 0,
) -> Dict[str, Any]:
    """Skip metadata and continue pipeline with safe defaults."""
    return {
        "file_name": file_name,
        "dataset_description": "",
        "field_names": [],
        "fields": [],
        "num_rows": 0,
        "num_columns": 0,
        "probing": probing_telemetry_fields(
            goal_state,
            extraction_code=extraction_code,
            error=error,
            skipped=True,
            codegen_status="failure",
            rag_snippet_count=rag_snippet_count,
        ),
    }
