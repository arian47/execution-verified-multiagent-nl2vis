#!/usr/bin/env python3
"""Shared VisEval execute(): re-render framework and Pi chart code to SVG.

The timeout formula is a copy of backend/agent_framework/quality/execution_eval.py
_viz_timeout_seconds. If that function changes, this copy drifts.
Upgrade path: import it once the runner is allowed to load the framework.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from viseval.agent import ChartExecutionResult

VIZ_TIMEOUT_FLOOR = 45
VIZ_TIMEOUT_CAP = 120

PREAMBLE = """\
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

def _plt_noop(*args, **kwargs):
    return None

plt.show = _plt_noop
plt.close = _plt_noop
"""

EPILOGUE = """\
import io as _io
_buf = _io.StringIO()
_nums = plt.get_fignums()
if _nums:
    plt.figure(_nums[-1])
    plt.savefig(_buf, format="svg")
    open("_last.svg", "w", encoding="utf-8").write(_buf.getvalue())
"""


def viz_timeout_seconds(code: str) -> int:
    low = (code or "").lower()
    signals = (
        low.count("go.figure"),
        low.count("make_subplots"),
        low.count("to_html"),
        low.count("add_trace"),
        low.count("add_histogram"),
        low.count("read_csv"),
    )
    extra = min(75, max(0, sum(signals) - 2) * 5)
    return min(VIZ_TIMEOUT_CAP, VIZ_TIMEOUT_FLOOR + extra)


def raising_code(reason: str) -> str:
    return f"raise RuntimeError({reason!r})\n"


def execute(code: str, context: dict, log_name: str | None = None) -> ChartExecutionResult:
    timeout = viz_timeout_seconds(code)
    tmp = Path(tempfile.mkdtemp(prefix="viseval-exec-"))
    try:
        for table in context.get("tables") or []:
            src = Path(table)
            shutil.copy(src, tmp / src.name)
        script = tmp / "_chart.py"
        script.write_text(PREAMBLE + "\n" + code + "\n" + EPILOGUE, encoding="utf-8")
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        cache = Path(__file__).resolve().parent / "runs" / "mplconfig"
        cache.mkdir(parents=True, exist_ok=True)
        env["MPLCONFIGDIR"] = str(cache)
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=tmp,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return ChartExecutionResult(False, error_msg=f"Timed out after {timeout}s.")
        svg_path = tmp / "_last.svg"
        if proc.returncode != 0 or not svg_path.is_file():
            err = (proc.stderr or proc.stdout or "No SVG was written.").strip()
            return ChartExecutionResult(False, error_msg=err[-2000:])
        svg = svg_path.read_text(encoding="utf-8")
        if log_name:
            Path(log_name).write_text(svg, encoding="utf-8")
        return ChartExecutionResult(True, svg_string=svg)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
