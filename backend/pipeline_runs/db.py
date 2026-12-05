"""SQLite index for pipeline runs (metadata + file path)."""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from tools.db_paths import ensure_conversations_db

logger = logging.getLogger(__name__)

_DB_PATH = ensure_conversations_db()
_thread_local = threading.local()


def _get_connection() -> sqlite3.Connection:
    conn = getattr(_thread_local, "connection", None)
    if conn is None:
        conn = sqlite3.connect(str(_DB_PATH), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        _thread_local.connection = conn
    return conn


def _close_connection() -> None:
    conn = getattr(_thread_local, "connection", None)
    if conn is not None:
        try:
            conn.close()
        except Exception as e:
            logger.error("Error closing pipeline_runs db connection: %s", e)
        finally:
            _thread_local.connection = None


def init_pipeline_runs_db() -> None:
    conn = None
    try:
        conn = _get_connection()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id           TEXT PRIMARY KEY,
                conversation_id  TEXT NOT NULL,
                path             TEXT NOT NULL DEFAULT 'GUI',
                status           TEXT NOT NULL DEFAULT 'running',
                intent           TEXT,
                created_at       TEXT NOT NULL,
                updated_at       TEXT NOT NULL,
                file_relpath     TEXT NOT NULL
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_pipeline_runs_conversation "
            "ON pipeline_runs (conversation_id, created_at DESC)"
        )
        conn.commit()
        logger.info("pipeline_runs index initialized")
    except sqlite3.Error as e:
        logger.error("Failed to initialize pipeline_runs table: %s", e)
        raise
    finally:
        if conn:
            _close_connection()


def upsert_run_index(
    *,
    run_id: str,
    conversation_id: str,
    path: str,
    status: str,
    intent: Optional[str],
    file_relpath: str,
    created_at: Optional[str] = None,
    updated_at: Optional[str] = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    created = created_at or now
    updated = updated_at or now
    conn = None
    try:
        conn = _get_connection()
        conn.execute(
            """
            INSERT INTO pipeline_runs (
                run_id, conversation_id, path, status, intent,
                created_at, updated_at, file_relpath
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status = excluded.status,
                intent = excluded.intent,
                updated_at = excluded.updated_at,
                file_relpath = excluded.file_relpath
            """,
            (
                run_id,
                conversation_id,
                path,
                status,
                intent,
                created,
                updated,
                file_relpath,
            ),
        )
        conn.commit()
    finally:
        if conn:
            _close_connection()


def list_run_index(
    *,
    conversation_id: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    conn = None
    try:
        conn = _get_connection()
        if conversation_id:
            rows = conn.execute(
                """
                SELECT run_id, conversation_id, path, status, intent,
                       created_at, updated_at, file_relpath
                FROM pipeline_runs
                WHERE conversation_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT run_id, conversation_id, path, status, intent,
                       created_at, updated_at, file_relpath
                FROM pipeline_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        if conn:
            _close_connection()


def get_run_index(run_id: str) -> Optional[Dict[str, Any]]:
    conn = None
    try:
        conn = _get_connection()
        row = conn.execute(
            """
            SELECT run_id, conversation_id, path, status, intent,
                   created_at, updated_at, file_relpath
            FROM pipeline_runs WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        if conn:
            _close_connection()
