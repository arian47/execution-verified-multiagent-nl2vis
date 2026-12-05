"""Resolve agent LLM provider from config.yaml (no hardcoded provider defaults)."""

from __future__ import annotations


def require_agent_provider(agent_name: str) -> str:
    """
    Return the configured provider for ``agent_name`` from config.yaml.

    Raises ValueError if the resolved config has no provider string.
    """
    from agentic.core.config import get_agent_config

    cfg = get_agent_config(agent_name)
    provider = (cfg.get("provider") or "").strip().lower()
    if not provider:
        raise ValueError(
            f"No LLM provider configured for agent '{agent_name}'. "
            "Set llm_routing.default_provider (and optional "
            f"llm_routing.agents.{agent_name}.provider) in backend/config.yaml."
        )
    return provider
