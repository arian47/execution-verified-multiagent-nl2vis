"""Paths for pipeline run trace storage."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

_ENV_DATA_DIR = "PIPELINE_RUNS_DIR"


def _backend_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def get_pipeline_runs_data_dir() -> Path:
    raw = (os.environ.get(_ENV_DATA_DIR) or "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (_backend_dir() / "data" / "pipeline_runs").resolve()


def run_file_path(conversation_id: str, run_id: str) -> Path:
    safe_conv = (conversation_id or "unknown").strip() or "unknown"
    safe_run = (run_id or "").strip()
    return get_pipeline_runs_data_dir() / safe_conv / f"{safe_run}.json"


def ensure_pipeline_runs_layout() -> Path:
    root = get_pipeline_runs_data_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root
