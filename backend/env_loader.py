"""Load dotenv files regardless of process working directory."""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

_BACKEND_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _BACKEND_ROOT.parent
_LOADED = False


def load_project_dotenv() -> None:
    """Load repo-root then backend/.env (backend wins for local dev secrets)."""
    global _LOADED
    if _LOADED:
        return
    load_dotenv(_REPO_ROOT / ".env")
    load_dotenv(_BACKEND_ROOT / ".env", override=True)
    _LOADED = True
