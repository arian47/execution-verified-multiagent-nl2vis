"""Provider / model routing limits for codegen agents."""

from agentic.core.config.codegen_settings import _pipeline_value


def get_codegen_context_max_chars() -> int:
    """Max total chars for WorkerCoder goal+plan+style+file_context (rough budget)."""
    try:
        n = int(_pipeline_value("codegen_context_max_chars", None) or 12000)
    except (TypeError, ValueError):
        n = 12000
    return max(4000, min(n, 32000))
