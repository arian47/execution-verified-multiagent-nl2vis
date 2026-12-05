"""Codegen quality harness, verifier, and repair tuning getters."""

import os

from agentic.core.config.codegen_settings import _flag, _pipeline_value


def get_codegen_execution_verify() -> bool:
    """When True, CodegenHarness runs sandbox execution before marking code shippable."""
    return _flag(_pipeline_value("codegen_execution_verify"), True)


def get_codegen_deliver_partial() -> bool:
    """When False (default), non-shippable codegen is not placed in the editor."""
    return _flag(_pipeline_value("codegen_deliver_partial"))


def get_codegen_deliver_until_executable() -> bool:
    """
    When True (default), the outer reliability loop keeps retrying with strategy
    rotation until sandbox execution succeeds or a deterministic fallback passes.
    """
    return _flag(_pipeline_value("codegen_deliver_until_executable"), True)


def get_codegen_reliability_max_rounds() -> int:
    """Outer orchestrator-worker passes before deterministic fallback."""
    try:
        n = int(_pipeline_value("codegen_reliability_max_rounds", None) or 4)
    except (TypeError, ValueError):
        n = 4
    return max(1, min(n, 8))


def get_codegen_reliability_max_total_attempts() -> int:
    """Hard cap on inner harness attempts summed across outer rounds."""
    try:
        n = int(_pipeline_value("codegen_reliability_max_total_attempts", None) or 24)
    except (TypeError, ValueError):
        n = 24
    return max(4, min(n, 48))


def get_codegen_reliability_wall_clock_sec() -> int:
    """Optional wall-clock safety valve for codegen reliability loop (0 = disabled)."""
    try:
        n = int(_pipeline_value("codegen_reliability_wall_clock_sec", None) or 180)
    except (TypeError, ValueError):
        n = 180
    return max(0, min(n, 600))


def get_codegen_deliver_partial_debug() -> bool:
    """
    When True (default), failed codegen attempts are written to pipeline run NDJSON
    (``codegen_failure_trace``) without putting code in the editor.
    """
    return _flag(_pipeline_value("codegen_deliver_partial_debug"), True)


def get_codegen_orchestrator_decompose() -> bool:
    """
    When True (default), the OrchestratorAgent calls the planner model to decompose
    the task into a schema-validated ExecutionPlan (one task per file). When False,
    it deterministically emits a single task (legacy behavior) — useful for
    reproducible offline codegen runs.
    """
    return _flag(_pipeline_value("codegen_orchestrator_decompose"), True)


def get_codegen_orchestrator_max_tasks() -> int:
    """Upper bound on worker tasks the orchestrator may emit (cost/depth guard)."""
    try:
        n = int(_pipeline_value("codegen_orchestrator_max_tasks", None) or 6)
    except (TypeError, ValueError):
        n = 6
    return max(1, min(n, 12))


def get_codegen_execution_min_loops() -> int:
    """Minimum worker retries when execution_verify is enabled."""
    try:
        n = int(_pipeline_value("codegen_execution_min_loops", None) or 4)
    except (TypeError, ValueError):
        n = 4
    return max(1, min(n, 12))


def get_codegen_verifier_fail_open() -> bool:
    """
    When False (default), verifier parse/infra failures reject outputs and trigger a
    repair retry (fail-closed) — a verifier that cannot confirm the output is no
    longer treated as a pass. When True, verifier parse/infra failures are
    non-blocking. The harness additionally forces fail-open when sandbox execution
    is disabled (see ``CodegenHarness``), so non-execution runs are not hard-blocked
    by verifier infrastructure issues.
    """
    return _flag(_pipeline_value("codegen_verifier_fail_open"))


def get_codegen_fence_downgrade_window() -> int:
    """Attempts of fenced output after repeated structured-JSON transport failures."""
    try:
        n = int(_pipeline_value("codegen_fence_downgrade_window", None) or 2)
    except (TypeError, ValueError):
        n = 2
    return max(1, n)


def get_codegen_allow_execution_skipped_for_visualization() -> bool:
    """
    When True, OUTCOME_SKIPPED may still be considered shippable for visualization tasks.
    Default False to avoid shipping outputs that were not actually runtime-validated.
    """
    return _flag(_pipeline_value("codegen_allow_execution_skipped_for_visualization"))


def get_codegen_max_attempts() -> int:
    """
    Hard ceiling on total codegen attempts (initial + retries).

    Verification-loop research shows rounds 1-2 capture most reachable improvement
    and deep loops oscillate; we cap at 6 by default ("wide, not deep").
    """
    try:
        n = int(_pipeline_value("codegen_max_attempts", None) or 6)
    except (TypeError, ValueError):
        n = 6
    return max(2, min(n, 8))


def resolve_codegen_max_retries(requested: int, *, execution_verify: bool) -> int:
    """Ensure enough attempts when sandbox execution is on, within a hard ceiling."""
    ceiling = get_codegen_max_attempts() - 1
    if not execution_verify:
        return max(0, min(requested, ceiling))
    floor = get_codegen_execution_min_loops() - 1
    return min(max(requested, floor), ceiling)


def get_codegen_dependency_search_enabled() -> bool:
    """When True, harness may append FTS snippets on NameError/AttributeError repair."""
    return _flag(_pipeline_value("codegen_dependency_search_enabled"))


def get_codegen_dependency_search_max_queries() -> int:
    try:
        n = int(_pipeline_value("codegen_dependency_search_max_queries", 3) or 3)
    except (TypeError, ValueError):
        n = 3
    return max(1, min(n, 8))


def get_codegen_dependency_search_snippet_chars() -> int:
    try:
        n = int(_pipeline_value("codegen_dependency_search_snippet_chars", 400) or 400)
    except (TypeError, ValueError):
        n = 400
    return max(80, min(n, 4000))


def get_codegen_dependency_hints_for_logic() -> bool:
    """Append compact dependency-doc hints to WorkerCoder context when True. Default False."""
    return _flag(_pipeline_value("codegen_dependency_hints_for_logic"))


def get_codegen_diagnostics_enabled() -> bool:
    """
    When True, the pipeline emits NDJSON ``codegen_diagnostic`` lines during codegen.

    Precedence: CODEGEN_DIAGNOSTICS env, then config.
    """
    raw = (os.environ.get("CODEGEN_DIAGNOSTICS") or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    try:
        return bool(_pipeline_value("codegen_diagnostics", False))
    except Exception:
        return False
