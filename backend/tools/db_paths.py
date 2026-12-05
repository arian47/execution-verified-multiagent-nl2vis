"""SQLite persistence paths (conversations + pipeline run index)."""

from __future__ import annotations

import shutil
from pathlib import Path

from tools.paths import (
    CONVERSATIONS_DB,
    LEGACY_CONVERSATIONS_DB,
    LEGACY_DATA_CONVERSATIONS_DB,
    migrate_data_layout,
)

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_ROOT / "data"


def ensure_conversations_db() -> Path:
    """Return the conversations DB path, creating dirs and migrating legacy locations."""
    migrate_data_layout()
    if LEGACY_CONVERSATIONS_DB.is_dir():
        shutil.rmtree(LEGACY_CONVERSATIONS_DB)
    return CONVERSATIONS_DB
