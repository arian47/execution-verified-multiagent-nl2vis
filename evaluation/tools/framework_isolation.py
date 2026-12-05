#!/usr/bin/env python3
"""Redirect framework writes before any other framework import.

Call install() as the first framework import in a runner. It wraps the
provider SDKs, then patches uploads, the conversations database, and the
trace and env-cache directories.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

_REPO = Path(__file__).resolve().parents[2]
_BACKEND = _REPO / "backend"
_BATCH: Optional[Path] = None
_ITEM_DIR: Optional[Path] = None


def _usage():
    name = "usage_capture"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parent / "usage_capture.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install(batch_root: Path) -> Dict[str, str]:
    """Patch paths. Import tools.paths / database / pipeline_runs.db here only."""
    global _BATCH
    _usage().install_sdk()

    batch_root = Path(batch_root).resolve()
    _BATCH = batch_root
    (batch_root / "pipeline_runs").mkdir(parents=True, exist_ok=True)
    (batch_root / "env").mkdir(parents=True, exist_ok=True)
    (batch_root / "uploads").mkdir(parents=True, exist_ok=True)

    os.environ["PIPELINE_RUNS_DIR"] = str(batch_root / "pipeline_runs")
    os.environ["ENV_COMPAT_CACHE_DIR"] = str(batch_root / "env")
    os.environ.setdefault("MPLBACKEND", "Agg")

    backend = str(_BACKEND)
    if backend not in sys.path:
        sys.path.insert(0, backend)

    import tools.paths as paths
    import tools.database as database
    import pipeline_runs.db as run_db

    db_path = batch_root / "conversations.db"
    database.DB_PATH = str(db_path)
    run_db._DB_PATH = db_path
    begin_item("install")
    return readback()


def begin_item(label: str) -> Path:
    """Point uploads at a fresh temp folder for one item."""
    import tools.paths as paths

    if _BATCH is None:
        raise RuntimeError("install() was not called")
    folder = Path(
        tempfile.mkdtemp(prefix=f"{label}-", dir=str(_BATCH / "uploads"))
    )
    global _ITEM_DIR
    _ITEM_DIR = folder
    paths.UPLOADS_DIR = folder
    return folder


def readback() -> Dict[str, Any]:
    """Values the framework getters return after the patch."""
    from pathlib import Path as P

    import pipeline_runs.db as run_db
    import tools.database as database
    import tools.paths as paths
    from agentic.core.env_snapshot import _default_cache_path
    from execution.sandbox import get_data_dir
    from pipeline_runs.config import get_pipeline_runs_data_dir

    return {
        "uploads_dir_attr": str(paths.UPLOADS_DIR),
        "get_uploads_dir": str(paths.get_uploads_dir()),
        "get_data_dir": str(get_data_dir()),
        "database_db_path": str(database.DB_PATH),
        "pipeline_runs_db_path": str(run_db._DB_PATH),
        "get_pipeline_runs_data_dir": str(get_pipeline_runs_data_dir()),
        "env_cache_path": str(_default_cache_path(P(_REPO))),
    }
