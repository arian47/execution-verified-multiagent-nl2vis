"""Pipeline section getters: probing, metadata, orchestrator flags."""

import logging
import os
from typing import Any, Dict

logger = logging.getLogger(__name__)


def get_pipeline_config() -> dict:
    """
    Return top-level ``pipeline`` section from config.yaml (may be empty).
    """
    import agentic.core.config as _cfg

    config = _cfg.load_config()
    return config.get("pipeline", {}) or {}


def _coerce_optional_string(value: Any, *, max_len: int = 4000) -> str:
    """
    Accept only non-empty strings for prompt override text.
    """
    if not isinstance(value, str):
        return ""
    s = value.strip()
    if not s:
        return ""
    return s[:max_len]


def get_metadata_codegen_instruction_overrides() -> Dict[str, str]:
    """
    Append-only metadata codegen overrides from
    ``pipeline.step_instruction_overrides.metadata_codegen``.
    """
    pipeline = get_pipeline_config()
    step_overrides = pipeline.get("step_instruction_overrides", {}) or {}
    metadata = step_overrides.get("metadata_codegen") or {}
    if not isinstance(metadata, dict):
        logger.warning(
            "pipeline.step_instruction_overrides.metadata_codegen must be a mapping"
        )
        return {"goal_append": "", "plan_append": ""}
    return {
        "goal_append": _coerce_optional_string(metadata.get("goal_append")),
        "plan_append": _coerce_optional_string(metadata.get("plan_append")),
    }


def use_custom_dataset_grounding(intent: str) -> bool:
    """
    Intent-based dataset grounding (GUI default).

    - dataset_with_goal: always custom probing + metadata extraction.
    - dataset_explore: LIDA unless ``use_custom_probing_agent`` (or env) is enabled.
    """
    normalized = (intent or "").strip()
    if normalized == "dataset_with_goal":
        return True
    if normalized == "dataset_explore":
        return get_use_custom_probing_agent()
    return False


def get_use_custom_probing_agent() -> bool:
    """
    When True, ``dataset_explore`` uses CustomDataProbingAgent + MetadataExtractionAgent.
    ``dataset_with_goal`` always uses custom grounding regardless of this flag.
    When False (default), explore uses LIDA DataSummarizer + GoalGenerator.
    """
    raw = (os.environ.get("PIPELINE_USE_CUSTOM_PROBING_AGENT") or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return bool(get_pipeline_config().get("use_custom_probing_agent", False))


def get_use_orchestrator_worker() -> bool:
    """
    When True, ``create_codegen_pipeline()`` is used for visualization/metadata codegen.

    Precedence: USE_ORCHESTRATOR_WORKER env (1/true/yes) then
    ``pipeline.use_orchestrator_worker`` in config.yaml.
    """
    raw = (os.environ.get("USE_ORCHESTRATOR_WORKER") or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    try:
        return bool(get_pipeline_config().get("use_orchestrator_worker", False))
    except Exception:
        return False


def get_metadata_probe_max_codegen_loops() -> int:
    """Max codegen iterations for custom metadata probing (``task_mode=metadata_extraction``)."""
    from agentic.core.config.codegen_settings import _pipeline_value

    try:
        n = int(_pipeline_value("metadata_probe_max_codegen_loops", 3) or 3)
    except (TypeError, ValueError):
        n = 3
    return max(1, min(n, 8))
