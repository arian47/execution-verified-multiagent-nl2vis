"""
Run probing-agent metadata extraction Python in a subprocess with a timeout.

The script must read ``sys.argv[1]`` (path to the data file) and print one JSON line
to stdout (last non-empty line is parsed).
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)


def run_metadata_python(code: str, data_file: Path, *, timeout_sec: int = 90) -> Dict[str, Any]:
    """
    Write ``code`` to a temp script, run ``python script <data_file>``, parse last JSON stdout line.
    """
    td = Path(tempfile.mkdtemp(prefix="meta_probe_"))
    script = td / "_extract.py"
    script.write_text(code, encoding="utf-8")
    try:
        r = subprocess.run(
            [sys.executable, str(script), str(data_file)],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"metadata extraction script timed out after {timeout_sec}s") from e
    if r.returncode != 0:
        err = (r.stderr or "")[:4000]
        out = (r.stdout or "")[:2000]
        raise RuntimeError(f"metadata script exit {r.returncode}: stderr={err!r} stdout_head={out!r}")

    lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("metadata script produced empty stdout")
    last = lines[-1]
    try:
        obj = json.loads(last)
    except json.JSONDecodeError:
        obj = json.loads((r.stdout or "").strip())
    if not isinstance(obj, dict):
        raise RuntimeError("metadata script JSON root must be an object")
    return obj
