"""Metadata script execution and execution-time retry logic."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from agentic.data_probing.codegen_runner import _retry_feedback_from_error
from agentic.data_probing.context import default_metadata_summary, probing_telemetry_fields
from agentic.data_probing.parsing import extract_and_validate_python
from agentic.data_probing.progress import emit_probe_progress
from execution.metadata_script_exec import run_metadata_python

logger = logging.getLogger(__name__)


def execute_metadata_probe(
    *,
    code: str,
    tmp_path: Path,
    file_name: str,
    goal_state: Dict[str, Any],
    rag_snippet_count: int,
    codegen_runner: Any,
    codegen_goal: str,
    plan: str,
    file_section: str,
    max_codegen_loops: int,
    stream_callback: Optional[Callable[[str], None]],
    codegen_stream: Optional[Callable[[str], None]],
    on_status: Optional[Callable[..., None]],
) -> Tuple[Optional[Dict[str, Any]], str]:
    try:
        raw_summary = run_metadata_python(code, tmp_path)
        return _normalize_data_summary(
            raw_summary,
            file_name=file_name,
            goal_state=goal_state,
            code=code,
            rag_snippet_count=rag_snippet_count,
        ), code
    except Exception as exec_err:
        retry_plan = plan + "\n\n## Retry corrective feedback\n" + _retry_feedback_from_error(str(exec_err))
        if stream_callback:
            stream_callback(
                "<thought>Metadata code execution failed; retrying once with corrective feedback...</thought>\n"
            )
        emit_probe_progress(
            "Metadata script failed — regenerating probe code...",
            stream_callback=None,
            on_status=on_status,
            status_agent="worker_coder",
        )
        max_loops = max(1, min(max_codegen_loops, 8))
        fenced_retry = codegen_runner.run(
            goal=codegen_goal,
            plan=retry_plan,
            style="Not applicable (metadata extraction only).",
            file_section=(file_section or "")[:12000],
            max_loops=max_loops,
            stream_callback=codegen_stream,
            task_mode="metadata_extraction",
        )
        code2, err_msg2, partial2 = extract_and_validate_python(fenced_retry)
        if err_msg2:
            return default_metadata_summary(
                file_name=file_name,
                goal_state=goal_state,
                error=err_msg2,
                extraction_code=partial2,
                rag_snippet_count=rag_snippet_count,
            ), code2
        try:
            raw_summary = run_metadata_python(code2, tmp_path)
            return _normalize_data_summary(
                raw_summary,
                file_name=file_name,
                goal_state=goal_state,
                code=code2,
                rag_snippet_count=rag_snippet_count,
            ), code2
        except Exception as exec_err2:
            logger.warning("metadata execution failed after retry; skipping metadata: %s", exec_err2)
            if stream_callback:
                stream_callback(
                    "<thought>Metadata probing execution failed after retry; continuing with default metadata.</thought>\n"
                )
            return default_metadata_summary(
                file_name=file_name,
                goal_state=goal_state,
                error=str(exec_err2),
                extraction_code=code2,
                rag_snippet_count=rag_snippet_count,
            ), code2


def _normalize_data_summary(
    raw_summary: Dict[str, Any],
    *,
    file_name: str,
    goal_state: Dict[str, Any],
    code: str,
    rag_snippet_count: int,
) -> Dict[str, Any]:
    fields = raw_summary.get("fields")
    if not isinstance(fields, list):
        fields = []
    field_names = raw_summary.get("field_names")
    if not isinstance(field_names, list):
        field_names = [f.get("column") for f in fields if isinstance(f, dict) and f.get("column")]

    return {
        "file_name": raw_summary.get("file_name") or file_name,
        "dataset_description": raw_summary.get("dataset_description") or "",
        "fields": fields,
        "field_names": field_names,
        "num_rows": int(raw_summary.get("num_rows") or 0),
        "num_columns": int(raw_summary.get("num_columns") or len(field_names)),
        "probing": probing_telemetry_fields(
            goal_state,
            extraction_code=code,
            skipped=False,
            codegen_status="success",
            rag_snippet_count=rag_snippet_count,
        ),
    }
