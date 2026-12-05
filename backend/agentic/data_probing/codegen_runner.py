"""Codegen adapter wiring for custom metadata probe scripts."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from agentic.core.config import get_codegen_structured_json_response, get_metadata_codegen_instruction_overrides
from agent_framework.utils.code_extraction import REPLACE_BLOCK_FENCE_MARKER

from agentic.data_probing.parsing import extract_and_validate_python
from agentic.data_probing.progress import emit_probe_progress
from agentic.data_probing.rag import format_rag_plan_section

__all__ = ["build_metadata_codegen_inputs", "run_metadata_codegen_with_retry"]


def build_metadata_codegen_inputs(
    *,
    goal_state: Dict[str, Any],
    intent: str,
    rag_snippets: List[str],
) -> Tuple[str, str]:
    plan_parts: List[str] = []
    rag_section = format_rag_plan_section(rag_snippets)
    if rag_section:
        plan_parts.append(rag_section)
    plan = "\n\n".join(plan_parts) or "Use stable pandas metadata extraction patterns."
    overrides = get_metadata_codegen_instruction_overrides()
    if overrides["plan_append"]:
        plan += "\n\n## Step-specific metadata codegen plan override\n" + overrides["plan_append"]

    codegen_goal = (
        "Generate a standalone Python metadata extraction script per the SCRIPT CONTRACT.\n"
        f"Router intent: {intent!r}.\n"
        f"User_goal_explicit: {goal_state.get('user_goal_explicit')!r}.\n"
        f"Interpreted visualization goal: {goal_state.get('interpreted_goal')!r}.\n"
        "The script reads the file path from sys.argv[1] and prints one JSON object to stdout."
    )
    if overrides["goal_append"]:
        codegen_goal += "\n\nStep-specific metadata codegen goal override:\n" + overrides["goal_append"]
    return codegen_goal, plan


def _retry_feedback_from_error(err_text: str) -> str:
    return (
        "CRITICAL CORRECTION:\n"
        "- Return runnable Python only.\n"
        "- Keep imports stable and never shadow sys/json/pd/pandas.\n"
        "- Metadata output is flexible: return a valid JSON object summarizing the dataset.\n"
        "- Include only keys that are meaningful for this dataset; do not assume tabular columns exist.\n"
        f"- Prior attempt failure: {err_text}"
    )


def _append_validation_retry_hints(retry_feedback: str) -> str:
    if get_codegen_structured_json_response():
        return retry_feedback + (
            "\n- Return one JSON object with keys `reasoning` and `script_source` only. "
            "`reasoning`: 2–3 short sentences only (no essays). "
            "Put the entire Python program inside `script_source` as a JSON string. "
            "No markdown fences, no __FULL_FILE_IN_FENCES_BELOW__, no `patches` array."
        )
    return retry_feedback + (
        "\n- Do not wrap executable code in ```markdown fences.\n"
        "- If using JSON patches, set replace_block to "
        f"{REPLACE_BLOCK_FENCE_MARKER} and provide full script in ```python."
    )


def run_metadata_codegen_with_retry(
    *,
    codegen_runner: Any,
    codegen_goal: str,
    plan: str,
    file_section: str,
    max_codegen_loops: int,
    stream_callback: Optional[Callable[[str], None]],
    codegen_stream: Optional[Callable[[str], None]],
    on_status: Optional[Callable[..., None]],
) -> Tuple[str, Optional[str], str]:
    codegen_stream = codegen_stream or stream_callback
    max_loops = max(1, min(max_codegen_loops, 8))
    file_section_trimmed = (file_section or "")[:12000]

    fenced = codegen_runner.run(
        goal=codegen_goal,
        plan=plan,
        style="Not applicable (metadata extraction only).",
        file_section=file_section_trimmed,
        max_loops=max_loops,
        stream_callback=codegen_stream,
        task_mode="metadata_extraction",
    )
    code, err_msg, partial = extract_and_validate_python(fenced)
    if not err_msg:
        return code, None, partial

    retry_feedback = _append_validation_retry_hints(_retry_feedback_from_error(err_msg))
    retry_plan = plan + "\n\n## Retry corrective feedback\n" + retry_feedback

    if stream_callback:
        stream_callback("<thought>Retrying metadata pipeline once with corrective feedback...</thought>\n")
    emit_probe_progress(
        "Retrying metadata probe script generation...",
        stream_callback=None,
        on_status=on_status,
        status_agent="worker_coder",
    )
    fenced_retry = codegen_runner.run(
        goal=codegen_goal,
        plan=retry_plan,
        style="Not applicable (metadata extraction only).",
        file_section=file_section_trimmed,
        max_loops=max_loops,
        stream_callback=codegen_stream,
        task_mode="metadata_extraction",
    )
    return extract_and_validate_python(fenced_retry)
