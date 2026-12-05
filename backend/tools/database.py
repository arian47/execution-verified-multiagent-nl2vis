"""
SQLite-backed conversation history storage.

Stores conversation history as JSON so it persists across API calls
and server restarts.
"""

import sqlite3
import json
import logging
import threading
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone

from tools.db_paths import ensure_conversations_db

logger = logging.getLogger(__name__)

DB_PATH = str(ensure_conversations_db())

_CONVERSATION_EXTRA_COLUMNS = (
    ("user_id", "TEXT"),
    ("title", "TEXT"),
    ("preview", "TEXT"),
    ("last_run_id", "TEXT"),
    ("last_intent", "TEXT"),
    ("snapshot_json", "TEXT NOT NULL DEFAULT '{}'"),
)

# Thread-local storage for connections
_thread_local = threading.local()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(obj: Any) -> Any:
    """Convert pandas/numpy/datetime leftovers so conversation snapshots persist."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    # pandas Timestamp / NaT without importing pandas at module import time
    iso = getattr(obj, "isoformat", None)
    if callable(iso):
        try:
            return iso()
        except Exception:
            return str(obj)
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:
            pass
    return str(obj)


def _dumps_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, default=_json_default)


def _get_connection() -> sqlite3.Connection:
    """
    Return a connection to the SQLite database.
    Uses thread-local storage to ensure thread safety.
    """
    try:
        conn = getattr(_thread_local, 'connection', None)
        if conn is None:
            conn = sqlite3.connect(DB_PATH, timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
            _thread_local.connection = conn
        return conn
    except sqlite3.Error as e:
        logger.error(f"Failed to connect to database: {e}")
        raise


def _close_connection() -> None:
    """Close the thread-local database connection."""
    conn = getattr(_thread_local, 'connection', None)
    if conn is not None:
        try:
            conn.close()
        except Exception as e:
            logger.error(f"Error closing database connection: {e}")
        finally:
            _thread_local.connection = None


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(row[1] == column for row in rows)


def _migrate_conversations_schema(conn: sqlite3.Connection) -> None:
    for name, col_type in _CONVERSATION_EXTRA_COLUMNS:
        if not _column_exists(conn, table="conversations", column=name):
            conn.execute(f"ALTER TABLE conversations ADD COLUMN {name} {col_type}")


def init_db() -> None:
    """Create the conversations table if it does not exist."""
    conn = None
    try:
        conn = _get_connection()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id          TEXT PRIMARY KEY,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL,
                history     TEXT NOT NULL DEFAULT '[]'
            )
        """)
        _migrate_conversations_schema(conn)
        conn.commit()
        logger.info("Database initialized at %s", DB_PATH)
    except sqlite3.Error as e:
        logger.error(f"Failed to initialize database: {e}")
        raise
    finally:
        if conn:
            _close_connection()


def _parse_snapshot(raw: Optional[str]) -> Dict[str, Any]:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _row_to_record(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "title": row["title"],
        "preview": row["preview"],
        "last_run_id": row["last_run_id"],
        "last_intent": row["last_intent"],
        "snapshot": _parse_snapshot(row["snapshot_json"]),
        "history": json.loads(row["history"]),
    }


def get_conversation(conversation_id: str) -> Optional[List[Dict]]:
    """
    Load conversation history from the database.

    Returns:
        A list of message dicts [{"role": "user"|"model", "parts": [{"text": "..."}]}],
        or None if the conversation does not exist.
    """
    record = get_conversation_record(conversation_id)
    if record is None:
        return None
    return record.get("history")


def get_conversation_record(conversation_id: str) -> Optional[Dict[str, Any]]:
    """Load full conversation row including metadata and history."""
    if not conversation_id:
        logger.warning("get_conversation_record called with empty conversation_id")
        return None

    conn = None
    try:
        conn = _get_connection()
        row = conn.execute(
            """
            SELECT id, user_id, created_at, updated_at, title, preview,
                   last_run_id, last_intent, snapshot_json, history
            FROM conversations WHERE id = ?
            """,
            (conversation_id,),
        ).fetchone()
        if row is None:
            return None
        return _row_to_record(row)
    except json.JSONDecodeError as e:
        logger.error("Corrupt JSON for conversation %s: %s", conversation_id, e)
        return None
    except sqlite3.Error as e:
        logger.error("Database error retrieving conversation %s: %s", conversation_id, e)
        return None
    except Exception as e:
        logger.error("Unexpected error retrieving conversation %s: %s", conversation_id, e)
        return None
    finally:
        if conn:
            _close_connection()


def get_conversation_owner(conversation_id: str) -> Optional[str]:
    """Return user_id for a conversation, or None if missing / unowned."""
    if not conversation_id:
        return None
    conn = None
    try:
        conn = _get_connection()
        row = conn.execute(
            "SELECT user_id FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        if row is None:
            return None
        return row["user_id"]
    except sqlite3.Error as e:
        logger.error("Database error reading owner for %s: %s", conversation_id, e)
        return None
    finally:
        if conn:
            _close_connection()


def upsert_conversation(
    conversation_id: str,
    history: List[Dict],
    *,
    user_id: Optional[str] = None,
    title: Optional[str] = None,
    preview: Optional[str] = None,
    last_run_id: Optional[str] = None,
    last_intent: Optional[str] = None,
    snapshot: Optional[Dict[str, Any]] = None,
) -> None:
    """Insert or update a conversation row with history and metadata."""
    if not conversation_id:
        logger.warning("upsert_conversation called with empty conversation_id")
        return

    if history is None:
        history = []

    now = utc_now_iso()
    try:
            history_json = _dumps_json(history)

    except (TypeError, ValueError) as e:
        logger.error("Failed to serialize conversation %s: %s", conversation_id, e)
        raise

    conn = None
    try:
        conn = _get_connection()
        existing = conn.execute(
            "SELECT created_at, user_id, title FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()

        if existing is None:
            snapshot_json = _dumps_json(snapshot or {})

            conn.execute(
                """
                INSERT INTO conversations (
                    id, created_at, updated_at, history, user_id, title, preview,
                    last_run_id, last_intent, snapshot_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    now,
                    now,
                    history_json,
                    user_id,
                    title,
                    preview,
                    last_run_id,
                    last_intent,
                    snapshot_json,
                ),
            )
        else:
            resolved_user_id = existing["user_id"]
            if resolved_user_id is None and user_id is not None:
                resolved_user_id = user_id
            sets = [
                "updated_at = ?",
                "history = ?",
                "user_id = ?",
            ]
            params: List[Any] = [now, history_json, resolved_user_id]
            if title is not None:
                sets.append("title = ?")
                params.append(title)
            if preview is not None:
                sets.append("preview = ?")
                params.append(preview)
            if last_run_id is not None:
                sets.append("last_run_id = ?")
                params.append(last_run_id)
            if last_intent is not None:
                sets.append("last_intent = ?")
                params.append(last_intent)
            if snapshot is not None:
                sets.append("snapshot_json = ?")
                params.append(_dumps_json(snapshot))

            params.append(conversation_id)
            conn.execute(
                f"UPDATE conversations SET {', '.join(sets)} WHERE id = ?",
                params,
            )
        conn.commit()
    except sqlite3.Error as e:
        logger.error("Database error saving conversation %s: %s", conversation_id, e)
        if conn:
            conn.rollback()
        raise
    finally:
        if conn:
            _close_connection()


def save_conversation(conversation_id: str, history: List[Dict]) -> None:
    """Backward-compatible save: updates history and updated_at only."""
    upsert_conversation(conversation_id, history)


def delete_conversation(conversation_id: str) -> bool:
    """
    Delete a conversation from the database.

    Returns:
        True if a row was deleted, False otherwise.
    """
    if not conversation_id:
        logger.warning("delete_conversation called with empty conversation_id")
        return False

    conn = None
    try:
        conn = _get_connection()
        cursor = conn.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )
        conn.commit()
        return cursor.rowcount > 0
    except sqlite3.Error as e:
        logger.error(f"Database error deleting conversation {conversation_id}: {e}")
        if conn:
            conn.rollback()
        return False
    except Exception as e:
        logger.error(f"Unexpected error deleting conversation {conversation_id}: {e}")
        if conn:
            conn.rollback()
        return False
    finally:
        if conn:
            _close_connection()


def list_all_conversation_ids() -> List[str]:
    """Return all conversation ids (internal migration/backfill)."""
    conn = None
    try:
        conn = _get_connection()
        rows = conn.execute("SELECT id FROM conversations ORDER BY updated_at DESC").fetchall()
        return [row["id"] for row in rows]
    except sqlite3.Error as e:
        logger.error("Database error listing all conversation ids: %s", e)
        return []
    finally:
        if conn:
            _close_connection()


def list_conversations(user_id: Optional[str] = None) -> List[Dict]:
    """Return conversation summaries, optionally scoped to a user."""
    conn = None
    try:
        conn = _get_connection()
        if user_id is None:
            rows = conn.execute(
                """
                SELECT id, user_id, created_at, updated_at, title, preview,
                       last_run_id, last_intent, snapshot_json
                FROM conversations
                WHERE user_id IS NULL
                ORDER BY updated_at DESC
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, user_id, created_at, updated_at, title, preview,
                       last_run_id, last_intent, snapshot_json
                FROM conversations
                WHERE user_id = ?
                ORDER BY updated_at DESC
                """,
                (user_id,),
            ).fetchall()
        out: List[Dict] = []
        for row in rows:
            out.append(
                {
                    "id": row["id"],
                    "user_id": row["user_id"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "title": row["title"],
                    "preview": row["preview"],
                    "last_run_id": row["last_run_id"],
                    "last_intent": row["last_intent"],
                    "snapshot": _parse_snapshot(row["snapshot_json"]),
                }
            )
        return out
    except sqlite3.Error as e:
        logger.error(f"Database error listing conversations: {e}")
        return []
    except Exception as e:
        logger.error(f"Unexpected error listing conversations: {e}")
        return []
    finally:
        if conn:
            _close_connection()
