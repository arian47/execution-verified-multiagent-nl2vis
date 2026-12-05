"""Gate 3 — sandbox execution (same environment as IDE preview)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent_framework.quality.completeness import find_script_blocks
from agent_framework.quality.execution_eval import evaluate_python_execution
from agent_framework.quality.languages import LanguageProfile
from agent_framework.quality.models import GateResult
from agent_framework.quality.taxonomy import (
    EXECUTION_FAILED,
    EXECUTION_HARNESS_ERROR,
    EXECUTION_NODE_UNAVAILABLE,
    EXECUTION_NO_RUNTIME_CHECK,
    EXECUTION_SKIPPED,
    EXECUTION_TIMEOUT,
    OUTCOME_NO_RUNTIME_CHECK,
    OUTCOME_OK,
)

logger = logging.getLogger(__name__)


def verify_python_execution(
    code: str,
    *,
    data_files: Optional[List[Dict[str, Any]]] = None,
    require_viz_artifact: bool = False,
    visualization_task: bool = False,
) -> GateResult:
    result = evaluate_python_execution(
        code,
        data_files=data_files,
        require_viz_artifact=require_viz_artifact,
        visualization_task=visualization_task,
    )
    if result.passed:
        return GateResult(
            gate="execution",
            passed=True,
            details={
                "preview_ready": result.preview_ready,
                "artifact_count": len(result.images),
                "execution_outcome": OUTCOME_OK,
                "returncode": result.returncode,
                "execution_ms": result.execution_ms,
            },
        )

    code_fail = result.failure_code or EXECUTION_FAILED
    if "timed out" in (result.stderr or "").lower():
        code_fail = EXECUTION_TIMEOUT
    if code_fail == EXECUTION_HARNESS_ERROR:
        code_fail = EXECUTION_HARNESS_ERROR

    from agent_framework.quality.context_budget import synthesize_text_sync

    return GateResult(
        gate="execution",
        passed=False,
        failure_code=code_fail,
        message=result.message or result.preview_hint or "Execution failed.",
        details={
            "stderr": synthesize_text_sync(
                result.stderr or "",
                purpose="execution verifier: stderr for repair",
                target_chars=3000,
            ),
            "stdout": synthesize_text_sync(
                result.stdout or "",
                purpose="execution verifier: stdout for repair",
                target_chars=1000,
            ),
            "preview_ready": result.preview_ready,
            "returncode": result.returncode,
            "missing_files": result.missing_files,
        },
    )


def _extract_script_bodies(html: str) -> List[str]:
    return [
        match.group(1).strip()
        for match in find_script_blocks(html)
        if match.group(1).strip()
    ]


def _try_playwright_html_smoke(html: str) -> Optional[GateResult]:
    """
    Headless Chromium load when Playwright + Chromium are available.

    Returns:
        - ``None`` when Playwright/Chromium are unavailable (no runtime check possible).
        - ``GateResult(passed=True)`` when the page rendered with no JS runtime errors.
        - ``GateResult(passed=False)`` when the page raised a runtime/render error —
          this is a real, counted gate failure (not swallowed).
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None

    try:
        playwright = sync_playwright().start()
    except Exception as exc:
        logger.debug("Playwright runtime unavailable: %s", exc)
        return None

    try:
        try:
            browser = playwright.chromium.launch(headless=True)
        except Exception as exc:
            # Chromium binary not installed — cannot run a runtime check.
            logger.debug("Chromium unavailable for HTML smoke: %s", exc)
            return None

        page_errors: List[str] = []
        try:
            page = browser.new_page()
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.set_content(html, wait_until="domcontentloaded", timeout=15_000)
            # Give inline scripts (e.g. D3 render) a moment to execute and throw.
            page.wait_for_timeout(300)
        except Exception as exc:
            return GateResult(
                gate="execution",
                passed=False,
                failure_code=EXECUTION_FAILED,
                message=f"Headless browser failed to render the page: {exc}",
                details={"runtime_error_type": "BrowserRenderError"},
            )
        finally:
            try:
                browser.close()
            except Exception:
                pass

        if page_errors:
            from agent_framework.quality.context_budget import synthesize_text_sync

            joined = "\n".join(page_errors[:5])
            return GateResult(
                gate="execution",
                passed=False,
                failure_code=EXECUTION_FAILED,
                message=(
                    "JavaScript runtime error during headless render: "
                    + "; ".join(page_errors[:3])
                ),
                details={
                    "runtime_error_type": "PageError",
                    "page_errors": page_errors[:5],
                    "stderr": synthesize_text_sync(
                        joined,
                        purpose="html smoke: page errors for repair",
                        target_chars=3000,
                    ),
                },
            )
        return GateResult(
            gate="execution",
            passed=True,
            details={
                "execution_outcome": OUTCOME_OK,
                "playwright_smoke": True,
                "runtime_check": True,
            },
        )
    finally:
        try:
            playwright.stop()
        except Exception:
            pass


def verify_html_js_execution(
    html: str,
    *,
    require_script: bool = True,
) -> GateResult:
    scripts = _extract_script_bodies(html)
    if require_script and not scripts:
        return GateResult(
            gate="execution",
            passed=False,
            failure_code=EXECUTION_FAILED,
            message="No non-empty <script> blocks found.",
        )

    node = shutil.which("node")
    if not node:
        # No syntax or runtime check possible. OUTCOME_SKIPPED is fail-closed for
        # shippable viz unless explicitly allowed (see CodegenHarness).
        return GateResult(
            gate="execution",
            passed=True,
            details={
                "execution_outcome": EXECUTION_SKIPPED,
                "runtime_check": False,
                "no_runtime_check": EXECUTION_NO_RUNTIME_CHECK,
                "warning": (
                    "Node.js not available; HTML/JS was not executed in a browser. "
                    "Preview may still fail at runtime — verify in the visualization panel."
                ),
            },
        )

    for i, script in enumerate(scripts):
        if not script:
            continue
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".js",
            delete=False,
            encoding="utf-8",
        ) as f:
            f.write(script)
            path = f.name
        try:
            proc = subprocess.run(
                [node, "--check", path],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode != 0:
                from agent_framework.quality.context_budget import synthesize_text_sync

                err = (proc.stderr or proc.stdout or "").strip()
                return GateResult(
                    gate="execution",
                    passed=False,
                    failure_code=EXECUTION_FAILED,
                    message=f"JavaScript syntax error in script block {i + 1}.",
                    details={
                        "stderr": synthesize_text_sync(
                            err,
                            purpose="node syntax check: stderr for repair",
                            target_chars=3000,
                        ),
                        "runtime_error_type": "SyntaxError",
                        "script_index": i,
                    },
                )
        except subprocess.TimeoutExpired:
            return GateResult(
                gate="execution",
                passed=False,
                failure_code=EXECUTION_TIMEOUT,
                message=f"Node syntax check timed out for script block {i + 1}.",
            )
        finally:
            try:
                Path(path).unlink(missing_ok=True)
            except Exception:
                pass

    pw = _try_playwright_html_smoke(html)
    if pw is not None:
        details = dict(pw.details or {})
        details["scripts_checked"] = len(scripts)
        return GateResult(
            gate="execution",
            passed=pw.passed,
            failure_code=pw.failure_code,
            message=pw.message,
            details=details,
        )

    # Node syntax check passed but no headless browser was available, so no runtime
    # validation happened. Surface this explicitly (counted in telemetry) rather than
    # claiming OUTCOME_OK.
    return GateResult(
        gate="execution",
        passed=True,
        details={
            "execution_outcome": OUTCOME_NO_RUNTIME_CHECK,
            "scripts_checked": len(scripts),
            "runtime_check": False,
            "no_runtime_check": EXECUTION_NO_RUNTIME_CHECK,
            "warning": (
                "Headless browser unavailable; only JavaScript syntax was checked. "
                "Verify the chart renders in the visualization panel."
            ),
        },
    )


def run_execution_gate(
    code: str,
    profile: LanguageProfile,
    *,
    data_files: Optional[List[Dict[str, Any]]] = None,
    enabled: bool = True,
    visualization_task: bool = False,
) -> GateResult:
    if not enabled:
        return GateResult(
            gate="execution",
            passed=True,
            details={"execution_outcome": EXECUTION_SKIPPED, "disabled": True},
        )

    if profile.profile_id == "python":
        from execution.sandbox import is_viz_code

        return verify_python_execution(
            code,
            data_files=data_files,
            require_viz_artifact=is_viz_code(code),
            visualization_task=visualization_task,
        )
    return verify_html_js_execution(html=code)
