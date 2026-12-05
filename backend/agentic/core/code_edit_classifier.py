"""Rule-based follow-up edit classifier for pipeline run modes."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from tools.code_artifacts import artifacts_summary_for_classifier, latest_code_for_stage

NEW_RUN_PATTERNS = (
    re.compile(r"\b(create|build|make|generate|draw|plot)\b.+\b(line chart|bar chart|scatter|heatmap|new chart|instead)\b", re.I),
    re.compile(r"\b(from scratch|start over|new visualization|different dataset|upload)\b", re.I),
)

EDIT_VIZ_PATTERNS = (
    re.compile(
        r"\b(change|update|fix|adjust|modify|tweak|edit|make|set)\b.+\b("
        r"chart|legend|title|axis|axes|color|colou?r|label|font|size|margin|"
        r"code|visualization|viz|graph|plot|bar|line|tick)\b",
        re.I,
    ),
    re.compile(r"\b(make the|use (green|blue|red|darker|lighter|bold|smaller|larger))\b", re.I),
)

EDIT_PROBING_PATTERNS = (
    re.compile(
        r"\b(fix|update|change|edit|modify)\b.+\b("
        r"probing|probe|extraction|metadata script|extract script|python script)\b",
        re.I,
    ),
    re.compile(r"\bprobing script\b", re.I),
)

CHAT_FOLLOWUP_PATTERNS = (
    re.compile(
        r"\b(explain|describe|why did|why does|how does|how do|what does|what is|what are|"
        r"debug|help me understand|walk me through|tell me about)\b",
        re.I,
    ),
    re.compile(r"\?$"),
)


def _looks_like_chat_followup(message: str) -> bool:
    if any(p.search(message) for p in CHAT_FOLLOWUP_PATTERNS):
        return True
    stripped = message.strip()
    if stripped.endswith("?"):
        return True
    return False


def _has_prior_artifact(registry: Dict[str, Any], stage: str) -> bool:
    return bool(latest_code_for_stage(registry, stage))


def classify_code_edit(
    user_message: str,
    *,
    code_artifacts: Optional[Dict[str, Any]] = None,
    files: Optional[List[Dict[str, Any]]] = None,
    editor_code: str = "",
    editor_artifact_stage: str = "",
    last_intent: str = "",
) -> Dict[str, Any]:
    """
    Classify a follow-up message as a code edit or a fresh pipeline run.

    Returns JSON-shaped dict with mode, target_stage, edit_instruction, confidence.
    """
    message = (user_message or "").strip()
    registry = code_artifacts if isinstance(code_artifacts, dict) else {}
    summary = artifacts_summary_for_classifier(registry)
    has_viz = _has_prior_artifact(registry, "visualization") or bool((editor_code or "").strip())
    has_probing = _has_prior_artifact(registry, "probing")

    if not message:
        return {"mode": "new_run", "target_stage": "", "edit_instruction": "", "confidence": 0.0}

    if files:
        for f in files:
            if not isinstance(f, dict):
                continue
            if f.get("on_disk") or str(f.get("content", "")).strip() or f.get("content_base64"):
                return {
                    "mode": "new_run",
                    "target_stage": "",
                    "edit_instruction": "",
                    "confidence": 0.95,
                    "reason": "new_file_upload",
                }

    if not summary and not has_viz:
        return {"mode": "new_run", "target_stage": "", "edit_instruction": "", "confidence": 0.0}

    for pattern in NEW_RUN_PATTERNS:
        if pattern.search(message):
            return {
                "mode": "new_run",
                "target_stage": "",
                "edit_instruction": "",
                "confidence": 0.85,
                "reason": "new_viz_goal",
            }

    for pattern in EDIT_PROBING_PATTERNS:
        if pattern.search(message) and has_probing:
            return {
                "mode": "edit",
                "target_stage": "probing",
                "edit_instruction": message,
                "confidence": 0.9,
                "reason": "probing_edit_phrase",
            }

    editor_stage = (editor_artifact_stage or "").strip().lower()
    if editor_code.strip() and editor_stage in ("probing", "metadata"):
        if any(p.search(message) for p in EDIT_PROBING_PATTERNS):
            return {
                "mode": "edit",
                "target_stage": "probing",
                "edit_instruction": message,
                "confidence": 0.8,
                "reason": "editor_probing_stage",
            }

    for pattern in EDIT_VIZ_PATTERNS:
        if pattern.search(message) and has_viz:
            return {
                "mode": "edit",
                "target_stage": "visualization",
                "edit_instruction": message,
                "confidence": 0.88,
                "reason": "viz_edit_phrase",
            }

    if has_viz and len(message.split()) <= 14 and not any(p.search(message) for p in NEW_RUN_PATTERNS):
        tweak_words = (
            "legend",
            "title",
            "axis",
            "color",
            "label",
            "font",
            "bold",
            "green",
            "blue",
            "red",
            "smaller",
            "larger",
            "margin",
            "tick",
        )
        lower = message.lower()
        if any(word in lower for word in tweak_words):
            return {
                "mode": "edit",
                "target_stage": "visualization",
                "edit_instruction": message,
                "confidence": 0.75,
                "reason": "short_viz_tweak",
            }

    if last_intent in ("dataset_with_goal", "dataset_explore", "visualization") and has_viz:
        if _looks_like_chat_followup(message):
            return {
                "mode": "chat_followup",
                "target_stage": "",
                "edit_instruction": "",
                "confidence": 0.82,
                "reason": "chat_followup_with_prior_viz",
            }
        return {
            "mode": "new_run",
            "target_stage": "",
            "edit_instruction": "",
            "confidence": 0.4,
            "reason": "ambiguous_with_prior_viz",
        }

    return {"mode": "new_run", "target_stage": "", "edit_instruction": "", "confidence": 0.0}


def apply_classification_to_context(ctx, classification: Dict[str, Any]) -> None:
    mode = str(classification.get("mode") or "new_run")
    target = str(classification.get("target_stage") or "")
    instruction = str(classification.get("edit_instruction") or "").strip()

    if mode == "chat_followup":
        ctx.run_mode = "chat_followup"
        ctx.edit_target_stage = ""
        ctx.edit_instruction = ""
        ctx.edit_base_code = ""
        return

    if mode != "edit" or not target:
        ctx.run_mode = "new_run"
        ctx.edit_target_stage = ""
        ctx.edit_instruction = ""
        ctx.edit_base_code = ""
        return

    ctx.edit_target_stage = target
    ctx.edit_instruction = instruction
    base_code, base_source = resolve_edit_base(ctx, target)
    ctx.edit_base_code = base_code
    if target == "visualization":
        ctx.run_mode = "edit_visualization"
    elif target == "probing":
        ctx.run_mode = "edit_probing"
    else:
        ctx.run_mode = "new_run"
    classification["edit_base_source"] = base_source


def resolve_edit_base(ctx, stage: str):
    from tools.code_artifacts import resolve_edit_base as _resolve

    return _resolve(ctx, stage)
