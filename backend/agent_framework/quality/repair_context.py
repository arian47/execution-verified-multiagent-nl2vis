"""
Static repair playbook snippets for common codegen execution failures.
"""

from __future__ import annotations

import re
from typing import List


_STATIC_PLAYBOOK: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"kaleido|write_image", re.I),
        "Plotly static export: prefer fig.show() for preview capture; "
        "if using write_image, ensure kaleido is installed.",
    ),
    (
        re.compile(r"KeyError|column", re.I),
        "Column mismatch: use only column names present in the dataset preview. "
        "Read file_section for exact names.",
    ),
    (
        re.compile(r"FileNotFoundError|No such file", re.I),
        "Data file missing: use the exact uploaded filename from file_context "
        "(e.g. pd.read_csv('name.csv')).",
    ),
    (
        re.compile(r"NameError|ImportError|ModuleNotFoundError", re.I),
        "Import error: use only modules listed in env_versions; "
        "add missing import at top of file.",
    ),
    (
        re.compile(r"fig\.show|artifact|preview", re.I),
        "Visualization not captured: end with fig.show() (Plotly) or equivalent "
        "so the sandbox can capture the chart artifact.",
    ),
]


def fetch_repair_search_snippets(
    query: str,
    *,
    max_queries: int | None = None,
    snippet_chars: int | None = None,
    operation_id: str | None = None,
) -> List[str]:
    text = (query or "").strip()
    if not text:
        return []
    cap = snippet_chars or 400
    limit = max_queries or 3
    from agent_framework.quality.context_budget import synthesize_text_sync

    out: List[str] = []
    for pattern, hint in _STATIC_PLAYBOOK:
        if pattern.search(text):
            out.append(
                synthesize_text_sync(
                    hint,
                    purpose="repair playbook hint",
                    target_chars=cap,
                )
            )
        if len(out) >= limit:
            break
    return out


def _first_text(payload: dict | None, *keys: str) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in keys:
        value = payload.get(key)
        if value:
            return str(value)
    return ""


def build_unified_repair_search_query(
    *,
    execution_error: dict | None = None,
    mismatch_diag: dict | None = None,
    operation_id: str | None = None,
) -> str:
    del operation_id
    parts = [
        _first_text(execution_error, "stderr", "message"),
        _first_text(mismatch_diag, "message", "failure_code"),
    ]
    return " ".join(part for part in parts if part).strip()


def should_search_for_repair(
    *,
    execution_error: dict | None = None,
    mismatch_diag: dict | None = None,
    operation_id: str | None = None,
) -> bool:
    del operation_id
    return bool(
        build_unified_repair_search_query(
            execution_error=execution_error,
            mismatch_diag=mismatch_diag,
        )
    )


def fetch_mismatch_search_hints_text(
    diag: dict,
    *,
    operation_id: str | None = None,
) -> str:
    del operation_id
    snippets = fetch_repair_search_snippets(
        _first_text(diag, "message", "failure_code")
    )
    return "\n".join(snippets)
