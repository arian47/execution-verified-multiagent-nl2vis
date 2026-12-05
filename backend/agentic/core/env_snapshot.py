"""
Hybrid local environment version probing and caching for dependency compatibility.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

_PYTHON_LIBS = ("python", "pandas", "numpy", "matplotlib", "seaborn", "plotly")
_JS_LIBS = ("d3",)


def _default_cache_path(repo_root: Path) -> Path:
    env_dir = os.environ.get("ENV_COMPAT_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / ".env_compat_snapshot.json"
    return repo_root / "data" / "system" / ".env_compat_snapshot.json"


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _python_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {}
    try:
        from importlib.metadata import PackageNotFoundError, version

        for lib in _PYTHON_LIBS:
            if lib == "python":
                continue
            try:
                versions[lib] = str(version(lib))
            except PackageNotFoundError:
                continue
            except Exception:
                continue
    except Exception:
        pass
    return versions


def _js_versions(frontend_dir: Path) -> Dict[str, str]:
    versions: Dict[str, str] = {}
    pkg = _read_json(frontend_dir / "package.json")
    deps = pkg.get("dependencies") if isinstance(pkg.get("dependencies"), dict) else {}
    if isinstance(deps, dict):
        for lib in _JS_LIBS:
            if lib in deps:
                versions[lib] = str(deps.get(lib))
    lock_raw = ""
    lock_path = frontend_dir / "package-lock.json"
    if lock_path.is_file():
        try:
            lock_raw = lock_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            lock_raw = ""
    if "d3" not in versions and '"node_modules/d3"' in lock_raw:
        versions["d3"] = "present_in_lockfile"
    return versions


def _lock_hash(frontend_dir: Path) -> str:
    lock = frontend_dir / "package-lock.json"
    if not lock.is_file():
        return ""
    try:
        raw = lock.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def get_env_compat_snapshot(
    *,
    repo_root: Path,
    cache_path: Path | None = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Probe once per environment fingerprint and cache under data/system/."""
    cache_path = cache_path or _default_cache_path(repo_root)
    cached = _read_json(cache_path)

    frontend_dir = repo_root / "frontend"
    env_key = {
        "python_tag": "python-runtime",
        "frontend_lock_hash": _lock_hash(frontend_dir),
    }
    env_key_str = json.dumps(env_key, sort_keys=True)
    env_key_hash = hashlib.sha256(env_key_str.encode("utf-8")).hexdigest()[:16]

    if (
        not force_refresh
        and isinstance(cached, dict)
        and cached.get("env_key_hash") == env_key_hash
        and isinstance(cached.get("versions"), dict)
    ):
        return cached

    versions = {
        "python": _python_versions(),
        "javascript_d3": _js_versions(frontend_dir),
    }
    snapshot_payload = {
        "snapshot_id": hashlib.sha256(
            json.dumps(versions, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16],
        "env_key_hash": env_key_hash,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "versions": versions,
    }
    _write_json(cache_path, snapshot_payload)
    return snapshot_payload


def compact_env_summary(snapshot: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    s = snapshot or {}
    versions = s.get("versions") if isinstance(s.get("versions"), dict) else {}
    py = versions.get("python") if isinstance(versions.get("python"), dict) else {}
    js = versions.get("javascript_d3") if isinstance(versions.get("javascript_d3"), dict) else {}
    return {
        "snapshot_id": s.get("snapshot_id"),
        "python_modules": sorted(list(py.keys()))[:12],
        "js_modules": sorted(list(js.keys()))[:12],
    }
