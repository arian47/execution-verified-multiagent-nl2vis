"""
Shared LLM provider dispatch.

All pipeline and agent code should call ``invoke_llm_for_agent`` (async wrapper in
``agent_framework.core.llm_router``) or ``invoke_llm_sync`` — not individual
``handle_*_connection`` modules.

Provider + model: ``backend/config.yaml`` (``llm_routing``).
Secrets + base URLs: ``backend/.env``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

KNOWN_PROVIDERS = frozenset(
    {
        "gemini",
        "minimax",
        "ollama",
        "llamacpp",
        "opencode",
        "openrouter",
        "anthropic",
        "nvidia",
        "mistral",
    }
)

# OpenAI-compatible chat/completions APIs (structured output via response_format).
OPENAI_COMPATIBLE_PROVIDERS = frozenset(
    {"minimax", "ollama", "llamacpp", "opencode", "openrouter", "mistral"}
)


def is_known_provider(provider: str) -> bool:
    return (provider or "").strip().lower() in KNOWN_PROVIDERS


def is_gemini_provider(provider: str) -> bool:
    return (provider or "").strip().lower() == "gemini"


def is_anthropic_provider(provider: str) -> bool:
    return (provider or "").strip().lower() == "anthropic"


def is_nvidia_provider(provider: str) -> bool:
    return (provider or "").strip().lower() == "nvidia"


def is_openai_compatible_provider(provider: str) -> bool:
    return (provider or "").strip().lower() in OPENAI_COMPATIBLE_PROVIDERS


def resolve_provider_handler(provider: str) -> Callable:
    """Return the sync ``handle_*_connection`` for a configured provider name."""
    name = (provider or "").strip().lower()
    if name == "gemini":
        from llm_providers.gemini_con import handle_connection

        return handle_connection
    if name == "minimax":
        from llm_providers.minimax_con import handle_minimax_connection

        return handle_minimax_connection
    if name == "ollama":
        from llm_providers.ollama_con import handle_ollama_connection

        return handle_ollama_connection
    if name == "llamacpp":
        from llm_providers.llamacpp_con import handle_llamacpp_connection

        return handle_llamacpp_connection
    if name == "opencode":
        from llm_providers.opencode_con import handle_opencode_connection

        return handle_opencode_connection
    if name == "openrouter":
        from llm_providers.openrouter_con import handle_openrouter_connection

        return handle_openrouter_connection
    if name == "anthropic":
        from llm_providers.anthropic_con import handle_anthropic_connection

        return handle_anthropic_connection
    if name == "nvidia":
        from llm_providers.nvidia_con import handle_nvidia_connection

        return handle_nvidia_connection
    if name == "mistral":
        from llm_providers.mistral_con import handle_mistral_connection

        return handle_mistral_connection
    raise ValueError(
        f"Unsupported LLM provider '{provider}'. "
        f"Allowed: {', '.join(sorted(KNOWN_PROVIDERS))}. "
        "Set llm_routing in backend/config.yaml."
    )


def invoke_llm_sync(
    *,
    agent_name: str,
    prompt: str,
    conversation_history=None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    stream_callback=None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Synchronous LLM call using config.yaml routing for ``agent_name``.

    Optional ``provider_override`` / ``model_override`` apply for this call only.
    """
    from agentic.core.config import resolve_agent_llm_config

    if not prompt or not isinstance(prompt, str):
        raise ValueError("prompt must be a non-empty string")

    llm_cfg = resolve_agent_llm_config(
        agent_name,
        provider_override=provider_override,
        model_override=model_override,
    )
    provider = llm_cfg["provider"]
    model = llm_cfg["model"]
    handler = resolve_provider_handler(provider)

    clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
    max_out = llm_cfg.get("max_output_tokens") or 0
    if max_out > 0 and "max_output_tokens" not in clean_kwargs:
        clean_kwargs["max_output_tokens"] = max_out

    logger.debug(
        "LLM invoke agent=%s provider=%s model=%s",
        agent_name,
        provider,
        model,
    )

    return handler(
        prompt=prompt,
        conversation_history=conversation_history,
        model_override=model,
        stream_callback=stream_callback,
        **clean_kwargs,
    )


def call_provider(
    provider: str,
    *,
    prompt: str,
    conversation_history=None,
    model_override=None,
    stream_callback=None,
    **kwargs,
) -> dict:
    """Low-level invoke when provider/model are already resolved (prefer ``invoke_llm_sync``)."""
    handler = resolve_provider_handler(provider)
    return handler(
        prompt=prompt,
        conversation_history=conversation_history,
        model_override=model_override,
        stream_callback=stream_callback,
        **kwargs,
    )
