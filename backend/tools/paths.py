"""Backend data directory layout: user uploads vs system persistence."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
SYSTEM_DIR = DATA_DIR / "system"

LEGACY_CONVERSATIONS_DB = BACKEND_ROOT / "conversations.db"
LEGACY_DATA_CONVERSATIONS_DB = DATA_DIR / "conversations.db"
CONVERSATIONS_DB = SYSTEM_DIR / "conversations.db"

LEGACY_DATA_SEARCH_DB = DATA_DIR / "search.db"
SYSTEM_SEARCH_DB = SYSTEM_DIR / "search.db"

_SQLITE_SIDEcars = ("-wal", "-shm", "-journal")


def ensure_data_dirs() -> None:
    """Create standard data subdirectories."""
    for d in (DATA_DIR, UPLOADS_DIR, SYSTEM_DIR, DATA_DIR / "pipeline_runs"):
        d.mkdir(parents=True, exist_ok=True)


def get_uploads_dir() -> Path:
    ensure_data_dirs()
    return UPLOADS_DIR


def get_system_dir() -> Path:
    ensure_data_dirs()
    return SYSTEM_DIR


def _move_sqlite_bundle(src: Path, dest: Path) -> None:
    """Move a SQLite file and common sidecar files."""
    if not src.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        return
    src.rename(dest)
    stem = src.name
    for suffix in _SQLITE_SIDEcars:
        side = src.parent / f"{stem}{suffix}"
        if side.is_file():
            side.rename(dest.parent / f"{dest.name}{suffix}")


def migrate_data_layout() -> None:
    """
    Idempotent migration: legacy DB paths → data/system/, user files stay in uploads/.
    """
    ensure_data_dirs()

    if LEGACY_CONVERSATIONS_DB.is_dir():
        shutil.rmtree(LEGACY_CONVERSATIONS_DB)

    if not CONVERSATIONS_DB.is_file() and LEGACY_CONVERSATIONS_DB.is_file():
        _move_sqlite_bundle(LEGACY_CONVERSATIONS_DB, CONVERSATIONS_DB)

    if not CONVERSATIONS_DB.is_file() and LEGACY_DATA_CONVERSATIONS_DB.is_file():
        _move_sqlite_bundle(LEGACY_DATA_CONVERSATIONS_DB, CONVERSATIONS_DB)

    if not SYSTEM_SEARCH_DB.is_file() and LEGACY_DATA_SEARCH_DB.is_file():
        _move_sqlite_bundle(LEGACY_DATA_SEARCH_DB, SYSTEM_SEARCH_DB)

    # Move stray user-facing files from data/ root into uploads/ (not system DBs).
    skip_names = {
        "conversations.db",
        "search.db",
        "pipeline_runs",
        "uploads",
        "system",
    }
    for suffix in _SQLITE_SIDEcars:
        skip_names.add(f"conversations.db{suffix}")
        skip_names.add(f"search.db{suffix}")

    try:
        for entry in DATA_DIR.iterdir():
            if not entry.is_file():
                continue
            if entry.name in skip_names:
                continue
            target = UPLOADS_DIR / entry.name
            if target.exists():
                continue
            entry.rename(target)
            logger.info("Migrated user file %s → uploads/", entry.name)
    except OSError as e:
        logger.warning("Could not migrate files from data/ root: %s", e)
