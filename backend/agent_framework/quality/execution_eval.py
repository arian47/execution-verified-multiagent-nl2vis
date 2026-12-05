"""
Shared Python sandbox evaluation — same rules as POST /execute and the preview panel.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from execution.plotly_capture import viz_epilogue, viz_preamble
from execution.sandbox import (
    build_preview_hint,
    ensure_referenced_data_files,
    get_data_dir,
    infer_capture_mode,
    infer_capture_mode_artifacts,
    is_viz_code,
    legacy_images_from_artifacts,
    list_data_dir_files,
    missing_referenced_files,
    normalize_captured_payload,
    sync_data_files,
)
from agent_framework.quality.taxonomy import (
    EXECUTION_FAILED,
    EXECUTION_HARNESS_ERROR,
    EXECUTION_MISSING_DATA,
    EXECUTION_NO_ARTIFACT,
    EXECUTION_TIMEOUT,
)


def _viz_timeout_seconds(code: str) -> int:
    """Scale sandbox timeout for multi-figure Plotly EDA scripts."""
    low = (code or "").lower()
    signals = (
        low.count("go.figure"),
        low.count("make_subplots"),
        low.count("to_html"),
        low.count("add_trace"),
        low.count("add_histogram"),
        low.count("read_csv"),
    )
    n = sum(signals)
    extra = min(75, max(0, n - 2) * 5)
    return min(120, 45 + extra)


@dataclass
class PythonExecutionResult:
    passed: bool
    stdout: str = ""
    stderr: str = ""
    images: List[str] = field(default_factory=list)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    preview_ready: bool = False
    preview_hint: str = ""
    returncode: int = 0
    failure_code: str = ""
    message: str = ""
    missing_files: List[str] = field(default_factory=list)
    execution_ms: float = 0.0
    is_viz: bool = False
    capture_mode: str = "none"


def _filter_benign_stderr(
    error: str,
    *,
    images: List[str],
    preview_ready: bool,
    capture_mode: str,
) -> str:
    """Match POST /execute: drop font-cache noise when capture succeeded."""
    if not images or not error:
        return error
    noisy = (
        "Fontconfig error" in error
        or "Matplotlib is building the font cache" in error
        or "Plotly capture failed" in error
        or "Kaleido browser setup" in error
    )
    if noisy and preview_ready and capture_mode != "none":
        return ""
    return error


def prepare_data_files_for_code(
    code: str,
    data_files: Optional[List[Dict[str, Any]]] = None,
) -> tuple[str, List[str], List[str]]:
    """
    Sync uploads and materialize referenced sample datasets.
    Returns (data_dir, written_names, missing_names).
    """
    data_dir = get_data_dir()
    os.makedirs(data_dir, exist_ok=True)
    written: List[str] = []
    if data_files:
        written = sync_data_files(data_dir, data_files)
    materialized = ensure_referenced_data_files(code, data_dir, written)
    written = list(dict.fromkeys([*written, *materialized]))
    missing = missing_referenced_files(code, data_dir, written)
    return data_dir, written, missing


def evaluate_python_execution(
    code: str,
    *,
    data_files: Optional[List[Dict[str, Any]]] = None,
    require_viz_artifact: Optional[bool] = None,
    visualization_task: bool = False,
) -> PythonExecutionResult:
    """
    Run Python in the preview sandbox and decide pass/fail using /execute semantics.
    """
    t0 = time.perf_counter()
    is_viz = is_viz_code(code)
    if require_viz_artifact is None:
        require_viz_artifact = is_viz

    try:
        data_dir, _written, missing = prepare_data_files_for_code(code, data_files)
        if missing:
            listing = ", ".join(list_data_dir_files(data_dir)) or "(empty)"
            hint = (
                f"Data file(s) not found: {', '.join(missing)}. "
                "Upload via chat, open the CSV in the editor, or place files in backend/data. "
                f"Present: {listing}"
            )
            return PythonExecutionResult(
                passed=False,
                preview_ready=False,
                preview_hint=hint,
                failure_code=EXECUTION_MISSING_DATA,
                message=hint,
                missing_files=missing,
                is_viz=is_viz,
                execution_ms=round((time.perf_counter() - t0) * 1000, 1),
            )

        preamble = ""
        sidecar_path = ""
        if is_viz:
            sidecar_fd, sidecar_path = tempfile.mkstemp(suffix=".json", prefix="viz_images_")
            os.close(sidecar_fd)
            preamble = viz_preamble(sidecar_path)

        epilogue = viz_epilogue(sidecar_path) if is_viz else ""
        output = ""
        error = ""
        returncode = 0

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(preamble)
            f.write(code)
            f.write(epilogue)
            temp_path = f.name

        timeout = _viz_timeout_seconds(code) if is_viz else 10
        exec_env = os.environ.copy()
        chrome_path = os.environ.get("CHROME_PATH") or os.environ.get("CHROMIUM_PATH")
        if chrome_path:
            exec_env["CHROME_PATH"] = chrome_path
            exec_env["CHROMIUM_PATH"] = chrome_path

        try:
            proc = subprocess.run(
                [sys.executable, temp_path],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=data_dir,
                env=exec_env,
            )
            output = proc.stdout or ""
            error = proc.stderr or ""
            returncode = int(proc.returncode or 0)
        except subprocess.TimeoutExpired:
            error = f"Execution timed out ({timeout}s limit)."
            returncode = -1
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

        images: List[str] = []
        artifacts: List[Dict[str, Any]] = []
        if is_viz and sidecar_path and os.path.exists(sidecar_path):
            try:
                with open(sidecar_path, "r", encoding="utf-8") as sf:
                    sidecar_payload = json.load(sf)
                    artifacts = normalize_captured_payload(sidecar_payload)
                    images = legacy_images_from_artifacts(artifacts)
            except Exception:
                pass
            finally:
                try:
                    os.remove(sidecar_path)
                except OSError:
                    pass

        capture_mode = (
            infer_capture_mode_artifacts(artifacts)
            if artifacts
            else infer_capture_mode(images)
        )

        preview_ready, preview_hint = build_preview_hint(
            is_viz=is_viz,
            images=images,
            error=error,
            output=output,
            data_dir=data_dir,
            capture_mode=capture_mode,
        )

        error = _filter_benign_stderr(
            error,
            images=images,
            preview_ready=preview_ready,
            capture_mode=capture_mode,
        )

        execution_ms = round((time.perf_counter() - t0) * 1000, 1)

        if preview_ready:
            return PythonExecutionResult(
                passed=True,
                stdout=output,
                stderr=error,
                images=images,
                artifacts=artifacts,
                preview_ready=True,
                preview_hint=preview_hint,
                returncode=returncode,
                is_viz=is_viz,
                capture_mode=capture_mode,
                execution_ms=execution_ms,
            )

        if returncode != 0 and not preview_ready:
            return PythonExecutionResult(
                passed=False,
                stdout=output,
                stderr=error,
                images=images,
                artifacts=artifacts,
                preview_ready=False,
                preview_hint=preview_hint or f"Process exited with code {returncode}.",
                returncode=returncode,
                failure_code=EXECUTION_FAILED,
                message=preview_hint or f"Process exited with code {returncode}.",
                is_viz=is_viz,
                capture_mode=capture_mode,
                execution_ms=execution_ms,
            )

        if error.strip() and not preview_ready:
            return PythonExecutionResult(
                passed=False,
                stdout=output,
                stderr=error,
                images=images,
                artifacts=artifacts,
                preview_ready=False,
                preview_hint=preview_hint,
                returncode=returncode,
                failure_code=EXECUTION_FAILED,
                message=preview_hint or error.strip()[:500],
                is_viz=is_viz,
                capture_mode=capture_mode,
                execution_ms=execution_ms,
            )

        if require_viz_artifact and is_viz and not images and not artifacts:
            return PythonExecutionResult(
                passed=False,
                stdout=output,
                stderr=error,
                images=images,
                preview_ready=False,
                preview_hint=preview_hint,
                returncode=returncode,
                failure_code=EXECUTION_NO_ARTIFACT,
                message=preview_hint or "No visualization captured.",
                is_viz=is_viz,
                capture_mode=capture_mode,
                execution_ms=execution_ms,
            )

        if (
            visualization_task
            and returncode == 0
            and not images
            and not artifacts
            and not preview_ready
        ):
            return PythonExecutionResult(
                passed=False,
                stdout=output,
                stderr=error,
                images=images,
                artifacts=artifacts,
                preview_ready=False,
                preview_hint=preview_hint,
                returncode=returncode,
                failure_code=EXECUTION_NO_ARTIFACT,
                message=preview_hint
                or (
                    "Visualization task requires a captured chart; call fig.show() or "
                    "plt.show() on the final figure."
                ),
                is_viz=is_viz,
                capture_mode=capture_mode,
                execution_ms=execution_ms,
            )

        if not is_viz and returncode == 0 and not error.strip():
            return PythonExecutionResult(
                passed=True,
                stdout=output,
                stderr=error,
                images=images,
                preview_ready=False,
                preview_hint="",
                returncode=returncode,
                is_viz=is_viz,
                capture_mode=capture_mode,
                execution_ms=execution_ms,
            )

        return PythonExecutionResult(
            passed=False,
            stdout=output,
            stderr=error,
            images=images,
            artifacts=artifacts,
            preview_ready=False,
            preview_hint=preview_hint,
            returncode=returncode,
            failure_code=EXECUTION_NO_ARTIFACT if is_viz else EXECUTION_FAILED,
            message=preview_hint or "Execution did not produce a valid result.",
            is_viz=is_viz,
            capture_mode=capture_mode,
            execution_ms=execution_ms,
        )
    except Exception as exc:
        return PythonExecutionResult(
            passed=False,
            stderr=str(exc),
            failure_code=EXECUTION_HARNESS_ERROR,
            message=str(exc),
            is_viz=is_viz_code(code),
            execution_ms=round((time.perf_counter() - t0) * 1000, 1),
        )


def execution_result_to_dict(result: PythonExecutionResult) -> Dict[str, Any]:
    """JSON-serializable execution result for API and pipeline callers."""
    return {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "images": result.images,
        "artifacts": result.artifacts,
        "preview_ready": result.preview_ready,
        "preview_hint": result.preview_hint,
        "returncode": result.returncode,
        "passed": result.passed,
        "failure_code": result.failure_code,
        "missing_files": result.missing_files,
        "execution_ms": result.execution_ms,
    }
