"""
Attempt-scoped, minimal prompts for WorkerCoder (context window budget).

Oversized fields are compressed via SynthesizerAgent rather than sliced.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from agent_framework.utils.data_files import filenames_in_text, is_named_file

from agent_framework.quality.context_budget import (
    fit_prompt_budget,
    goal_refit_chars,
    prompt_field_budgets,
    synthesize_code,
    synthesize_code_sync,
    synthesize_text,
    synthesize_text_sync,
)
from agentic.core.config import get_codegen_context_max_chars
from common.text_coerce import coerce_llm_text

PROFILE_INITIAL = "initial"
PROFILE_REPAIR = "repair"
PROFILE_TRUNCATION_CONTINUE = "truncation_continue"

_REPAIR_PRESERVE_NOTE = (
    "Fix the failure while preserving the planner architecture and stylist guide. "
    "Regenerate the complete runnable program; do not replace the visualization with "
    "unrelated generic EDA, placeholder data, or a different chart type unless the plan requires it."
)


def _try_parse_goal_json(goal: str) -> Dict[str, Any]:
    text = coerce_llm_text(goal)
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _extract_filenames(file_section: str, metadata: Dict[str, Any]) -> List[str]:
    names: List[str] = []
    fn = str(metadata.get("file_name") or "").strip()
    if is_named_file(fn):
        names.append(fn)
    names.extend(filenames_in_text(file_section))
    return list(dict.fromkeys(names))


def _compact_field(text: Any, *, max_chars: int, purpose: str) -> str:
    return synthesize_text_sync(
        coerce_llm_text(text),
        purpose=purpose,
        target_chars=max_chars,
    )


def build_codegen_core_contract(
    *,
    goal: str,
    plan: str,
    style: str,
    file_section: str = "",
    env_versions: Optional[Dict[str, Any]] = None,
    user_request: str = "",
    interpreted_goal: str = "",
    user_preference_summary: str = "",
) -> Dict[str, Any]:
    """Structured core contract; safe to reuse across harness attempts."""
    payload = _try_parse_goal_json(goal)
    md = payload.get("metadata_extraction") or {}
    if not isinstance(md, dict):
        md = {}
    dep = payload.get("dependency_env") or env_versions or {}
    if not isinstance(dep, dict):
        dep = {}

    intent = str(payload.get("user_request") or user_request or "").strip()
    if not intent and isinstance(payload.get("intent"), str):
        intent = payload.get("intent", "")

    pref = (user_preference_summary or "").strip()
    if not pref:
        pref = str(payload.get("user_preference_summary") or "").strip()
    if not pref and "MANDATORY user preferences:" in (style or ""):
        pref = (style or "").split("MANDATORY user preferences:", 1)[-1].strip().split("\n\n")[0].strip()

    viz_goal = (interpreted_goal or "").strip()
    if not viz_goal:
        probing = payload.get("probing_criteria") or {}
        if isinstance(probing, dict):
            viz_goal = str(probing.get("interpreted_visualization_goal") or "").strip()

    field_names = md.get("field_names") or []
    if isinstance(field_names, list):
        fields_preview = ", ".join(str(x) for x in field_names[:40])
    else:
        fields_preview = ""

    filenames = _extract_filenames(file_section, md)
    py_modules = dep.get("python_modules") or dep.get("modules") or []
    js_modules = dep.get("js_modules") or []

    dataset_description = str(md.get("dataset_description") or "").strip()

    return {
        "user_intent": _compact_field(
            intent, max_chars=2200, purpose="codegen core contract user_intent"
        ),
        "visualization_goal": _compact_field(
            viz_goal, max_chars=1400, purpose="codegen core contract visualization_goal"
        ),
        "file_name": str(md.get("file_name") or (filenames[0] if filenames else "")),
        "dataset_description": _compact_field(
            dataset_description,
            max_chars=600,
            purpose="codegen core contract dataset_description",
        ),
        "field_names_preview": _compact_field(
            fields_preview, max_chars=800, purpose="codegen core contract field_names"
        ),
        "num_rows": md.get("num_rows"),
        "num_columns": md.get("num_columns"),
        "filenames": filenames,
        "python_modules": list(py_modules)[:40] if isinstance(py_modules, list) else [],
        "js_modules": list(js_modules)[:20] if isinstance(js_modules, list) else [],
        "plan_compact": _compact_field(
            plan, max_chars=800, purpose="codegen core contract plan"
        ),
        "style_compact": _compact_field(
            style, max_chars=600, purpose="codegen core contract style"
        ),
        "user_preference_summary": _compact_field(
            pref, max_chars=800, purpose="codegen core contract preferences"
        ),
        "has_metadata": bool(md.get("field_names") or md.get("file_name")),
    }


def _format_core_goal(
    contract: Dict[str, Any], *, short: bool = False, file_section: str = ""
) -> str:
    lines: List[str] = []
    intent_budget = 500 if short else 1400
    intent = contract.get("visualization_goal") or contract.get("user_intent") or ""
    if intent:
        lines.append(
            "Visualization goal: "
            + _compact_field(
                intent,
                max_chars=intent_budget,
                purpose="codegen formatted visualization goal",
            )
        )
    elif contract.get("user_intent"):
        lines.append(
            "User request: "
            + _compact_field(
                contract["user_intent"],
                max_chars=400 if short else 1200,
                purpose="codegen formatted user request",
            )
        )

    fn = contract.get("file_name")
    if fn:
        lines.append(f"Data file (read by exact name in cwd): {fn}")
        lines.append(
            "Use open() with that basename only — never use chart titles or labels as file paths."
        )
        if "topology" in str(contract.get("dataset_description") or "").lower():
            lines.append(
                "JSON may be TopoJSON topology; use only installed libraries from the env list."
            )
    elif contract.get("filenames"):
        lines.append(f"Data files: {', '.join(contract['filenames'][:8])}")

    if contract.get("field_names_preview") and not short:
        rows = contract.get("num_rows")
        cols = contract.get("num_columns")
        shape = ""
        if rows is not None or cols is not None:
            shape = f" ({rows} rows, {cols} columns)"
        lines.append(f"Columns{shape}: {contract['field_names_preview']}")

    pref = str(contract.get("user_preference_summary") or "").strip()
    if pref:
        lines.append(
            "MANDATORY user preferences (apply to colors and styling): "
            + _compact_field(
                pref,
                max_chars=600 if short else 800,
                purpose="codegen formatted preferences",
            )
        )

    py_mod = contract.get("python_modules") or []
    if py_mod:
        lines.append(f"Installed Python modules (sample): {', '.join(str(m) for m in py_mod[:12])}")

    return "\n".join(lines).strip()


def _fit_codegen_prompt_budget(
    *,
    goal: str,
    plan: str,
    style: str,
    file_context: str,
    max_total: int,
) -> Dict[str, str]:
    """
    Sync fit for tests and sync call sites.

    Uses SynthesizerAgent (sync) when over budget.
    """
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None and loop.is_running():
        # Called from async context without await — use sync synthesizer path.
        return _fit_codegen_prompt_budget_sync(
            goal=goal,
            plan=plan,
            style=style,
            file_context=file_context,
            max_total=max_total,
        )

    return asyncio.run(
        fit_prompt_budget(
            goal=goal,
            plan=plan,
            style=style,
            file_context=file_context,
            max_total=max_total,
        )
    )


def _fit_codegen_prompt_budget_sync(
    *,
    goal: str,
    plan: str,
    style: str,
    file_context: str,
    max_total: int,
) -> Dict[str, str]:
    goal = coerce_llm_text(goal)
    plan = coerce_llm_text(plan)
    style = coerce_llm_text(style)
    file_context = coerce_llm_text(file_context)
    total = len(goal) + len(plan) + len(style) + len(file_context)
    if total <= max_total:
        return {"goal": goal, "plan": plan, "style": style, "file_context": file_context}

    budgets = prompt_field_budgets(max_total)
    plan = synthesize_text_sync(
        plan, purpose="codegen prompt plan", target_chars=budgets["plan"]
    )
    style = synthesize_text_sync(
        style, purpose="codegen prompt style", target_chars=budgets["style"]
    )
    file_context = synthesize_text_sync(
        file_context,
        purpose="codegen prompt file_context",
        target_chars=budgets["file_context"],
    )
    goal = synthesize_text_sync(
        goal, purpose="codegen prompt goal", target_chars=budgets["goal"]
    )
    fields = {"goal": goal, "plan": plan, "style": style, "file_context": file_context}
    refit = goal_refit_chars(fields, max_total)
    if refit is not None:
        fields["goal"] = synthesize_text_sync(
            fields["goal"], purpose="codegen prompt goal re-fit", target_chars=refit
        )
    return fields


def select_codegen_prompt_profile(
    *,
    attempt_num: int,
    last_failure_code: str = "",
    truncation_detected: bool = False,
) -> str:
    if truncation_detected:
        return PROFILE_TRUNCATION_CONTINUE
    if attempt_num > 1:
        return PROFILE_REPAIR
    return PROFILE_INITIAL


def render_worker_prompt_fields(
    contract: Dict[str, Any],
    profile: str,
    *,
    feedback: str = "",
    prior_source_tail: str = "",
    file_section: str = "",
) -> Dict[str, str]:
    """Map core contract + profile to WorkerCoder prompt_overrides fields (sync)."""
    max_total = get_codegen_context_max_chars()

    plan = contract.get("plan_compact") or ""
    style = contract.get("style_compact") or ""
    file_ctx = _initial_file_context(contract, file_section)

    if profile == PROFILE_TRUNCATION_CONTINUE:
        tail = synthesize_code_sync(
            prior_source_tail or "",
            purpose="truncation continue: prior source tail for repair",
            target_chars=1200,
            language="python",
        )
        goal = (
            "Continue the COMPLETE runnable program. Output the full file from the start "
            "(all imports through fig.show() or equivalent). Do not stop mid-statement.\n"
            f"{_REPAIR_PRESERVE_NOTE}\n\n"
            f"Prior output tail (continue from here):\n{tail}"
        )
        return _fit_codegen_prompt_budget_sync(
            goal=goal,
            plan=plan,
            style=style,
            file_context=file_ctx,
            max_total=max_total,
        )

    if profile == PROFILE_REPAIR:
        goal = _format_core_goal(contract, short=False, file_section=file_section)
        repair = (feedback or "").strip()
        if repair:
            excerpt_max = min(2400, max_total // 3)
            excerpt = synthesize_text_sync(
                repair,
                purpose="codegen repair feedback excerpt",
                target_chars=excerpt_max,
            )
            goal = f"{goal}\n\n{_REPAIR_PRESERVE_NOTE}\n\nREPAIR REQUIRED:\n{excerpt}"
        else:
            goal = f"{goal}\n\n{_REPAIR_PRESERVE_NOTE}"
        return _fit_codegen_prompt_budget_sync(
            goal=goal,
            plan=plan,
            style=style,
            file_context=file_ctx,
            max_total=max_total,
        )

    goal = _format_core_goal(contract, short=False, file_section=file_section)
    return _fit_codegen_prompt_budget_sync(
        goal=goal,
        plan=plan,
        style=style,
        file_context=file_ctx,
        max_total=max_total,
    )


async def render_worker_prompt_fields_async(
    contract: Dict[str, Any],
    profile: str,
    *,
    feedback: str = "",
    prior_source_tail: str = "",
    file_section: str = "",
) -> Dict[str, str]:
    """Async variant used by WorkerCoder generation loop."""
    max_total = get_codegen_context_max_chars()

    plan = contract.get("plan_compact") or ""
    style = contract.get("style_compact") or ""
    file_ctx = _initial_file_context(contract, file_section)

    if profile == PROFILE_TRUNCATION_CONTINUE:
        tail = await synthesize_code(
            prior_source_tail or "",
            purpose="truncation continue: prior source tail for repair",
            target_chars=1200,
            language="python",
        )
        goal = (
            "Continue the COMPLETE runnable program. Output the full file from the start "
            "(all imports through fig.show() or equivalent). Do not stop mid-statement.\n"
            f"{_REPAIR_PRESERVE_NOTE}\n\n"
            f"Prior output tail (continue from here):\n{tail}"
        )
        return await fit_prompt_budget(
            goal=goal,
            plan=plan,
            style=style,
            file_context=file_ctx,
            max_total=max_total,
        )

    if profile == PROFILE_REPAIR:
        goal = _format_core_goal(contract, short=False, file_section=file_section)
        repair = (feedback or "").strip()
        if repair:
            excerpt_max = min(2400, max_total // 3)
            excerpt = await synthesize_text(
                repair,
                purpose="codegen repair feedback excerpt",
                target_chars=excerpt_max,
            )
            goal = f"{goal}\n\n{_REPAIR_PRESERVE_NOTE}\n\nREPAIR REQUIRED:\n{excerpt}"
        else:
            goal = f"{goal}\n\n{_REPAIR_PRESERVE_NOTE}"
        return await fit_prompt_budget(
            goal=goal,
            plan=plan,
            style=style,
            file_context=file_ctx,
            max_total=max_total,
        )

    goal = _format_core_goal(contract, short=False, file_section=file_section)
    return await fit_prompt_budget(
        goal=goal,
        plan=plan,
        style=style,
        file_context=file_ctx,
        max_total=max_total,
    )


def _minimal_file_context(contract: Dict[str, Any], file_section: str) -> str:
    names = contract.get("filenames") or []
    fn = contract.get("file_name")
    if fn and fn not in names:
        names = [fn] + list(names)
    if names:
        return (
            "Attached files (reference by exact filename in cwd):\n"
            + "\n".join(f"- {n}" for n in names[:12])
        )
    return synthesize_text_sync(
        file_section, purpose="minimal file context", target_chars=400
    )


def _initial_file_context(contract: Dict[str, Any], file_section: str) -> str:
    if contract.get("has_metadata"):
        names = _minimal_file_context(contract, file_section)
        preview = synthesize_text_sync(
            file_section, purpose="schema/data preview for worker", target_chars=900
        )
        if preview:
            return f"{names}\n\nSchema/data preview:\n{preview}"
        return names
    return synthesize_text_sync(
        file_section, purpose="initial file context for worker", target_chars=3500
    )


def apply_codegen_worker_context(
    *,
    goal: str,
    plan: str,
    style: str,
    file_section: str = "",
    env_versions: Optional[Dict[str, Any]] = None,
    user_request: str = "",
    interpreted_goal: str = "",
) -> Dict[str, str]:
    """Initial compaction at CodegenPipelineAdapter entry (profile=initial)."""
    contract = build_codegen_core_contract(
        goal=goal,
        plan=plan,
        style=style,
        file_section=file_section,
        env_versions=env_versions,
        user_request=user_request,
        interpreted_goal=interpreted_goal,
    )
    return render_worker_prompt_fields(
        contract,
        PROFILE_INITIAL,
        file_section=file_section,
    )
