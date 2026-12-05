"""Shared Pydantic models for agent_framework."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class SearchReplaceDiff(BaseModel):
    """Search/replace diff for synthesizer merge (legacy AgentResult contract)."""

    target_file: str
    search_block: str
    replace_block: str


class WorkerBlockDiff(BaseModel):
    """Structured diff produced by a Worker for the Synthesizer pipeline state."""

    file_path: str
    language: str  # "python" | "javascript"
    block_id: Optional[str] = None
    original_content: str = ""
    modified_content: str = ""
    diff_type: str = "full_replace"  # "full_replace" | "block_replace" | "insert"
