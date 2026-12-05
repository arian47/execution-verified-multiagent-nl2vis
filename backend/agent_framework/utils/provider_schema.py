"""
Provider-aware JSON schema adaptation and structured-output capabilities.

Provider names are registered in ``llm_providers.routing.KNOWN_PROVIDERS``.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any, Dict

from llm_providers.routing import is_gemini_provider, is_openai_compatible_provider

logger = logging.getLogger(__name__)

# Providers verified for native JSON schema (excludes OpenCode/OpenRouter until confirmed).
NATIVE_STRUCTURED_JSON_OPENAI_COMPAT = frozenset({"minimax", "ollama", "llamacpp"})

# Schema-design rules for reliable constrained decoding (2026 guidance): keep a
# reasoning/planning field first so the model reasons before committing to the
# answer, and keep nesting shallow so the grammar state machine stays cheap and
# the "format tax" on reasoning quality stays low.
MAX_SCHEMA_NESTING_DEPTH = 3
REASONING_FIELD_NAMES = ("reasoning", "thoughts", "plan", "rationale")


def adapt_schema_for_provider(schema: Dict[str, Any], provider: str) -> Dict[str, Any]:
    """
    Return a provider-compatible schema variant from a canonical internal schema.

    Notes:
    - xAI tool/schema handling can reject explicit additionalProperties booleans.
      For safety we strip them when provider looks like xAI/Grok.
    """
    out = deepcopy(schema or {})
    prov = (provider or "").strip().lower()
    if prov in {"xai", "grok"}:
        _strip_key_recursive(out, "additionalProperties")
    return out


def _schema_depth(node: Any) -> int:
    """Max nesting of object/array containers (scalar leaves add no level)."""
    if isinstance(node, dict):
        node_type = node.get("type")
        props = node.get("properties")
        if node_type == "object" and isinstance(props, dict) and props:
            return 1 + max(_schema_depth(c) for c in props.values())
        if node_type == "array" and isinstance(node.get("items"), dict):
            return 1 + _schema_depth(node["items"])
        if isinstance(node.get("anyOf"), list) and node["anyOf"]:
            return max(_schema_depth(c) for c in node["anyOf"])
    return 0


def enforce_schema_design_rules(
    schema: Dict[str, Any], *, schema_name: str = ""
) -> Dict[str, Any]:
    """
    Return a schema variant that respects constrained-decoding design rules:
    a reasoning field is ordered first, and excessive nesting is logged.

    Constrained decoding guarantees syntax, not reasoning quality; placing the
    answer field before the reasoning field makes the model commit before it
    reasons. We reorder defensively so future schema edits cannot silently
    regress this property.
    """
    out = deepcopy(schema or {})
    props = out.get("properties")
    if isinstance(props, dict):
        reasoning_key = next(
            (k for k in REASONING_FIELD_NAMES if k in props), None
        )
        if reasoning_key and next(iter(props)) != reasoning_key:
            reordered = {reasoning_key: props[reasoning_key]}
            for k, v in props.items():
                if k != reasoning_key:
                    reordered[k] = v
            out["properties"] = reordered
    depth = _schema_depth(out)
    if depth > MAX_SCHEMA_NESTING_DEPTH:
        logger.warning(
            "Structured-output schema '%s' nests %d levels (>%d); deep nesting "
            "raises constrained-decoding failure risk.",
            schema_name or out.get("title") or "<anon>",
            depth,
            MAX_SCHEMA_NESTING_DEPTH,
        )
    return out


def provider_skips_native_structured_json(provider: str) -> bool:
    """Providers that should use fence/brevity prompts instead of native JSON schema."""
    return (provider or "").strip().lower() == "minimax"


def provider_supports_native_structured_json(provider: str) -> bool:
    """Whether native provider JSON schema is enabled for this provider."""
    prov = (provider or "").strip().lower()
    if is_gemini_provider(prov):
        return True
    return prov in NATIVE_STRUCTURED_JSON_OPENAI_COMPAT


def build_json_schema_kwargs(
    provider: str,
    schema: Dict[str, Any],
    *,
    schema_name: str,
    streaming: bool = False,
) -> Dict[str, Any]:
    """
    Provider-native structured JSON kwargs for chat/completions APIs.

    When ``streaming`` is True, returns ``{}`` so callers prefer token streaming
    and fence/parse fallback (restores pre-unification OpenCode chat behavior).

    Gemini uses ``response_json_schema``; verified OpenAI-compatible providers
    use ``response_format``. OpenCode is excluded until native schema is verified.
    """
    if streaming:
        return {}

    prov = (provider or "").strip().lower()
    if not provider_supports_native_structured_json(prov):
        return {}

    adapted = adapt_schema_for_provider(
        enforce_schema_design_rules(schema, schema_name=schema_name), prov
    )
    if is_gemini_provider(prov):
        return {
            "response_json_schema": adapted,
            "response_mime_type": "application/json",
        }
    if is_openai_compatible_provider(prov):
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": adapted,
                    "strict": False,
                },
            }
        }
    return {}


def minimax_extra_kwargs(provider: str) -> Dict[str, Any]:
    """Extra kwargs for MiniMax chat API."""
    if (provider or "").strip().lower() == "minimax":
        return {"reasoning_split": False}
    return {}


def _strip_key_recursive(node: Any, key: str) -> None:
    if isinstance(node, dict):
        node.pop(key, None)
        for v in node.values():
            _strip_key_recursive(v, key)
    elif isinstance(node, list):
        for item in node:
            _strip_key_recursive(item, key)
