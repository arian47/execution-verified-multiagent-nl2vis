"""Orchestrator-Worker codegen pipeline tuning getters (nested flat-map merge)."""

import os
from typing import Any, Dict, Optional

from agentic.core.config.pipeline import get_pipeline_config

_CODEGEN_NESTED_FLAT_MAP = {
    "profile": "codegen_profile",
    "fast_max_loops": "codegen_fast_max_loops",
    "merged_evaluators": "codegen_merged_evaluators",
    "combined_evaluator_fallback_to_split": "codegen_combined_evaluator_fallback_to_split",
    "extraction_repeat_threshold": "codegen_extraction_repeat_threshold",
    "circuit_breaker_logic_model": "codegen_circuit_breaker_logic_model",
    "enable_tool_submit_json": "codegen_enable_tool_submit_json",
    "fastpath_viz_codegen": "codegen_fastpath_viz_codegen",
    "fastpath_max_request_chars": "codegen_fastpath_max_request_chars",
    "metadata_probe_max_codegen_loops": "metadata_probe_max_codegen_loops",
    "staged_body_generation": "codegen_staged_body_generation",
    "plan_then_body": "codegen_plan_then_body",
    "plan_then_body_min_total_chars": "codegen_plan_then_body_min_total_chars",
    "structured_json_response": "codegen_structured_json_response",
    "early_exit_fast_on_static_ok": "codegen_early_exit_fast_on_static_ok",
    "fast_exit_after_syntax_ok": "codegen_fast_exit_after_syntax_ok",
    "patch_max_items": "codegen_patch_max_items",
    "visualization_delivery": "codegen_visualization_delivery",
    "diagnostics": "codegen_diagnostics",
    "dependency_search_enabled": "codegen_dependency_search_enabled",
    "dependency_search_max_queries": "codegen_dependency_search_max_queries",
    "dependency_search_snippet_chars": "codegen_dependency_search_snippet_chars",
    "dependency_hints_for_logic": "codegen_dependency_hints_for_logic",
    "execution_verify": "codegen_execution_verify",
    "deliver_partial": "codegen_deliver_partial",
    "deliver_partial_debug": "codegen_deliver_partial_debug",
    "execution_min_loops": "codegen_execution_min_loops",
    "verifier_fail_open": "codegen_verifier_fail_open",
    "allow_execution_skipped_for_visualization": "codegen_allow_execution_skipped_for_visualization",
    "context_max_chars": "codegen_context_max_chars",
    "max_output_tokens": "codegen_max_output_tokens",
    "fence_downgrade_window": "codegen_fence_downgrade_window",
}


def _flatten_codegen_nested_section(codegen: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(codegen, dict):
        return {}
    out: Dict[str, Any] = {}
    for k, v in codegen.items():
        if k == "fast" and isinstance(v, dict):
            if "exit_after_syntax_ok" in v:
                out["codegen_fast_exit_after_syntax_ok"] = v["exit_after_syntax_ok"]
            continue
        flat_k = _CODEGEN_NESTED_FLAT_MAP.get(k)
        if flat_k is not None:
            out[flat_k] = v
    return out


def _merged_pipeline_dict() -> Dict[str, Any]:
    """Merge ``pipeline.codegen`` with root-level flat keys. Flat keys win."""
    p = get_pipeline_config()
    base = {k: v for k, v in p.items() if k != "codegen"}
    codegen_flat = _flatten_codegen_nested_section(p.get("codegen"))
    return {**codegen_flat, **base}


def _pipeline_value(codegen_key: str, default: Any = None) -> Any:
    p = _merged_pipeline_dict()
    if codegen_key in p:
        return p[codegen_key]
    return default


def _flag(raw: Any, default: bool = False) -> bool:
    """Yes/no config value. Missing values use default."""
    if raw is None:
        return default
    return raw is True or str(raw).lower() in ("1", "true", "yes")


def get_codegen_efficiency_settings() -> Dict[str, Any]:
    """Codegen pipeline tuning: profile, optional merged evaluators, fast-path loop cap."""
    profile = str(_pipeline_value("codegen_profile", "auto") or "auto").strip().lower()
    if profile not in ("standard", "fast", "auto"):
        profile = "auto"
    try:
        fast_cap = int(_pipeline_value("codegen_fast_max_loops", 3) or 3)
    except (TypeError, ValueError):
        fast_cap = 3
    fast_cap = max(1, min(fast_cap, 8))
    merged_bool = _flag(_pipeline_value("codegen_merged_evaluators"))
    comb_fb_bool = _flag(_pipeline_value("codegen_combined_evaluator_fallback_to_split"), True)
    staged_bool = _flag(_pipeline_value("codegen_staged_body_generation"))
    plan_then_bool = _flag(_pipeline_value("codegen_plan_then_body"))
    try:
        plan_then_min = int(
            _pipeline_value("codegen_plan_then_body_min_total_chars", 0) or 0
        )
    except (TypeError, ValueError):
        plan_then_min = 0
    plan_then_min = max(0, plan_then_min)
    fast_syntax_exit_bool = _flag(_pipeline_value("codegen_fast_exit_after_syntax_ok"))
    return {
        "codegen_profile": profile,
        "codegen_fast_max_loops": fast_cap,
        "codegen_merged_evaluators": merged_bool,
        "codegen_combined_evaluator_fallback_to_split": comb_fb_bool,
        "codegen_staged_body_generation": staged_bool,
        "codegen_plan_then_body": plan_then_bool,
        "codegen_plan_then_body_min_total_chars": plan_then_min,
        "codegen_fast_exit_after_syntax_ok": fast_syntax_exit_bool,
    }


def get_codegen_structured_json_response() -> bool:
    """When True, worker codegen uses provider-native JSON schema where supported."""
    return _flag(_pipeline_value("codegen_structured_json_response"))


def get_codegen_merged_evaluators() -> bool:
    """When True, optional LLM verifier gate runs after execution passes."""
    return _flag(_pipeline_value("codegen_merged_evaluators"))


def get_codegen_plan_then_body() -> bool:
    return _flag(_pipeline_value("codegen_plan_then_body"))


def get_codegen_staged_body_generation() -> bool:
    return _flag(_pipeline_value("codegen_staged_body_generation"))


def get_chat_structured_json_response() -> bool:
    """When True, ChatAgent uses provider-native JSON schema."""
    p = _merged_pipeline_dict()
    raw = p.get("chat_structured_json_response")
    if raw is None:
        return get_codegen_structured_json_response()
    return _flag(raw)


def get_codegen_fast_exit_after_syntax_ok() -> bool:
    return _flag(_pipeline_value("codegen_fast_exit_after_syntax_ok"))


def get_codegen_combined_evaluator_fallback_to_split() -> bool:
    return _flag(_pipeline_value("codegen_combined_evaluator_fallback_to_split"), True)


def get_codegen_extraction_repeat_threshold() -> int:
    try:
        n = int(_pipeline_value("codegen_extraction_repeat_threshold", 2) or 2)
    except (TypeError, ValueError):
        n = 2
    return max(1, min(n, 8))


def get_codegen_circuit_breaker_logic_model() -> str:
    raw = _pipeline_value("codegen_circuit_breaker_logic_model")
    if raw is None:
        return ""
    return str(raw).strip()[:200]


def get_codegen_enable_tool_submit_json() -> bool:
    return _flag(_pipeline_value("codegen_enable_tool_submit_json"))


def get_codegen_fastpath_viz_codegen() -> bool:
    return _flag(_pipeline_value("codegen_fastpath_viz_codegen"))


def get_codegen_fastpath_max_request_chars() -> int:
    try:
        n = int(_pipeline_value("codegen_fastpath_max_request_chars", 400) or 400)
    except (TypeError, ValueError):
        n = 400
    return max(50, min(n, 8000))


def get_codegen_early_exit_fast_on_static_ok() -> bool:
    raw = _pipeline_value("codegen_early_exit_fast_on_static_ok")
    if raw is None:
        return True
    return raw is not False and str(raw).lower() not in ("0", "false", "no", "off")


def get_codegen_patch_max_items() -> int:
    try:
        n = int(_pipeline_value("codegen_patch_max_items", 0) or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, min(n, 50))


def get_codegen_visualization_delivery() -> str:
    raw = (os.environ.get("CODEGEN_VISUALIZATION_DELIVERY") or "").strip().lower()
    if raw in ("patch", "full_file"):
        return raw
    v = str(_pipeline_value("codegen_visualization_delivery", "full_file") or "full_file").strip().lower()
    return v if v in ("patch", "full_file") else "full_file"
