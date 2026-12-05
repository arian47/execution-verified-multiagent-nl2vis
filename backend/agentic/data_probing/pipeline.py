"""Custom metadata probe pipeline orchestration (no knowledge base)."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from agent_framework.compat import CodegenPipelineAdapter as CodegenRunner
from agentic.data_probing.codegen_runner import build_metadata_codegen_inputs, run_metadata_codegen_with_retry
from agentic.data_probing.context import (
    default_metadata_summary,
    filter_data_files,
    load_file_content,
    probing_telemetry_fields,
)
from agentic.data_probing.execute import execute_metadata_probe
from agentic.data_probing.goal_interpretation import interpret_visualization_goal
from agentic.data_probing.progress import emit_probe_progress
from agentic.data_probing.rag import fetch_probing_rag_snippets

logger = logging.getLogger(__name__)


def _column_tokens_from_preview(file_section: str) -> List[str]:
    tokens: List[str] = []
    for line in (file_section or "").splitlines()[:40]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.replace("|", ",").split(",") if p.strip()]
        tokens.extend(parts[:20])
        if len(tokens) >= 20:
            break
    return tokens[:20]


def run_metadata_probe_pipeline(
    *,
    llm_fn: Callable[[str], str],
    files: List[Dict[str, Any]],
    user_request: str,
    intent: str,
    file_section: str,
    max_codegen_loops: int = 4,
    stream_callback: Optional[Callable[[str], None]] = None,
    codegen_stream_callback: Optional[Callable[[str], None]] = None,
    on_status: Optional[Callable[..., None]] = None,
    probe_only: bool = False,
) -> Dict[str, Any]:
    """Linear flow: goal interpretation -> RAG snippets -> codegen script -> execute."""
    data_files = filter_data_files(files)
    if not data_files:
        logger.warning("metadata_probe_pipeline: no data files with content")
        return {
            "file_name": "unknown",
            "field_names": [],
            "fields": [],
            "num_rows": 0,
            "num_columns": 0,
            "dataset_description": "",
            "probing": {"error": "no_data_files"},
        }

    goal_state = interpret_visualization_goal(
        llm_fn,
        user_request=user_request,
        intent=intent,
        files=data_files,
    )
    emit_probe_progress(
        "Interpreting visualization goal from your request...",
        stream_callback=stream_callback,
        on_status=on_status,
    )

    file_info = data_files[0]
    file_name, content = load_file_content(file_info)

    suffix = Path(file_name).suffix
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=suffix,
        delete=False,
    )
    tmp.write(content)
    tmp.flush()
    tmp_path = Path(tmp.name)
    tmp.close()

    try:
        return _run_probe_with_temp_file(
            llm_fn=llm_fn,
            goal_state=goal_state,
            file_name=file_name,
            user_request=user_request,
            file_section=file_section,
            tmp_path=tmp_path,
            intent=intent,
            max_codegen_loops=max_codegen_loops,
            stream_callback=stream_callback,
            codegen_stream_callback=codegen_stream_callback,
            on_status=on_status,
            probe_only=probe_only,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def _run_probe_with_temp_file(
    *,
    llm_fn: Callable[[str], str],
    goal_state: Dict[str, Any],
    file_name: str,
    user_request: str,
    file_section: str,
    tmp_path: Path,
    intent: str,
    max_codegen_loops: int,
    stream_callback: Optional[Callable[[str], None]],
    codegen_stream_callback: Optional[Callable[[str], None]] = None,
    on_status: Optional[Callable[..., None]] = None,
    probe_only: bool = False,
) -> Dict[str, Any]:
    base_query = (user_request or file_name).strip()
    column_tokens = _column_tokens_from_preview(file_section)
    rag_snippets = fetch_probing_rag_snippets(
        base_query,
        file_name=file_name,
        column_tokens=column_tokens,
        intent=intent,
    )

    codegen_goal, plan = build_metadata_codegen_inputs(
        goal_state=goal_state,
        intent=intent,
        rag_snippets=rag_snippets,
    )

    if stream_callback:
        stream_callback("<thought>Running custom metadata extraction pipeline...</thought>\n")
    emit_probe_progress(
        "Generating metadata probe script...",
        stream_callback=stream_callback,
        on_status=on_status,
        status_agent="worker_coder",
    )

    codegen_runner = CodegenRunner()
    codegen_stream = codegen_stream_callback or stream_callback
    code, err_msg, partial = run_metadata_codegen_with_retry(
        codegen_runner=codegen_runner,
        codegen_goal=codegen_goal,
        plan=plan,
        file_section=file_section,
        max_codegen_loops=max_codegen_loops,
        stream_callback=stream_callback,
        codegen_stream=codegen_stream,
        on_status=on_status,
    )

    if err_msg:
        logger.warning("metadata pipeline failed after retry; skipping metadata: %s", err_msg)
        if stream_callback:
            stream_callback("<thought>Metadata probing failed after retry; continuing with default metadata.</thought>\n")
        return default_metadata_summary(
            file_name=file_name,
            goal_state=goal_state,
            error=err_msg,
            extraction_code=partial,
            rag_snippet_count=len(rag_snippets),
        )

    if probe_only:
        return {
            "file_name": file_name,
            "probing": probing_telemetry_fields(
                goal_state,
                extraction_code=code,
                skipped=False,
                codegen_status="success",
                rag_snippet_count=len(rag_snippets),
            ),
        }

    data_summary, _code = execute_metadata_probe(
        code=code,
        tmp_path=tmp_path,
        file_name=file_name,
        goal_state=goal_state,
        rag_snippet_count=len(rag_snippets),
        codegen_runner=codegen_runner,
        codegen_goal=codegen_goal,
        plan=plan,
        file_section=file_section,
        max_codegen_loops=max_codegen_loops,
        stream_callback=stream_callback,
        codegen_stream=codegen_stream,
        on_status=on_status,
    )
    return data_summary
