"""LLM routing and per-agent provider configuration."""

from typing import Any, Dict, Optional

# Last-resort model ids when config.yaml is missing a model for a provider.
_PROVIDER_FALLBACK_MODELS: Dict[str, str] = {
    "gemini": "gemini-2.0-flash",
    "minimax": "MiniMax-M2.5",
    "ollama": "llama3",
    "llamacpp": "local-model",
    "opencode": "minimax-m2.5",
    "openrouter": "google/gemma-4-31b-it:free",
    "anthropic": "claude-sonnet-5",
    "nvidia": "nvidia/nemotron-3-ultra-550b-a55b",
    "mistral": "codestral-latest",
}


def get_global_model_and_provider() -> dict:
    """
    Retrieve the global provider and model from config.yaml ``llm_routing``.

    Returns:
        Dictionary containing 'provider' and 'model' keys
    """
    import agentic.core.config as _cfg

    config = _cfg.load_config()
    llm_routing = config.get("llm_routing", {})
    provider = (llm_routing.get("default_provider") or "minimax").strip().lower()
    model = llm_routing.get("default_model") or _PROVIDER_FALLBACK_MODELS.get(provider, "MiniMax-M2.5")
    return {"provider": provider, "model": model}


def resolve_llm_model(
    provider: str,
    *,
    model_override: Optional[str] = None,
    agent_name: Optional[str] = None,
) -> str:
    """
    Resolve the model id for an LLM call.

    Precedence:
      1. Explicit ``model_override`` argument
      2. Per-agent ``llm_routing.agents.<agent_name>`` when provider matches
      3. Global ``llm_routing.default_provider`` / ``default_model`` when provider matches
      4. Built-in provider fallback (config file missing or mismatched provider)

    Model selection lives in config.yaml only; API keys stay in .env.
    """
    import agentic.core.config as _cfg

    prov = (provider or "").strip().lower()
    override = (model_override or "").strip()
    if override:
        return override

    if agent_name:
        cfg = _cfg.get_agent_config(agent_name)
        cfg_prov = (cfg.get("provider") or "").strip().lower()
        cfg_model = (cfg.get("model") or "").strip()
        if cfg_model and cfg_prov == prov:
            return cfg_model

    defaults = _cfg.get_global_model_and_provider()
    def_prov = (defaults.get("provider") or "").strip().lower()
    def_model = (defaults.get("model") or "").strip()
    if def_model and def_prov == prov:
        return def_model

    fallback = _PROVIDER_FALLBACK_MODELS.get(prov, "").strip()
    if fallback:
        return fallback

    raise ValueError(
        f"No model configured for provider '{prov}'. "
        "Set llm_routing.default_provider and default_model in backend/config.yaml."
    )


def resolve_agent_llm_config(
    agent_name: str,
    *,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve provider + model for an agent from config.yaml.

    Precedence: call-time overrides → ``llm_routing.agents.<agent_name>`` → global defaults.
    """
    import agentic.core.config as _cfg

    cfg = _cfg.get_agent_config(agent_name)
    provider = (provider_override or cfg.get("provider") or "minimax").strip().lower()
    explicit_model = (model_override or cfg.get("model") or "").strip()
    model = explicit_model or _cfg.resolve_llm_model(provider, agent_name=agent_name)
    try:
        max_output_tokens = int(cfg.get("max_output_tokens") or 0)
    except (TypeError, ValueError):
        max_output_tokens = 0
    return {
        "provider": provider,
        "model": model,
        "max_output_tokens": max_output_tokens,
    }


def get_agent_config(agent_name: str) -> dict:
    """
    Retrieve the configured provider and model for a specific agent.

    Falls back to global defaults, and then hardcoded defaults if missing.

    Args:
        agent_name: Name of the agent (e.g., 'coder', 'planner')

    Returns:
        Dictionary containing 'provider' and 'model' keys
    """
    import agentic.core.config as _cfg
    from agentic.core.config.codegen_settings import _merged_pipeline_dict

    config = _cfg.load_config()
    llm_routing = config.get("llm_routing", {})
    default_provider = (llm_routing.get("default_provider") or "minimax").strip().lower()
    default_model = (
        llm_routing.get("default_model")
        or _PROVIDER_FALLBACK_MODELS.get(default_provider, "MiniMax-M2.5")
    )

    # Specific agent overrides
    agent_configs = llm_routing.get("agents", {})
    specific_config = agent_configs.get(agent_name, {})

    provider = specific_config.get("provider", default_provider)
    model = specific_config.get("model", default_model)

    max_out = specific_config.get("max_output_tokens")
    if max_out is None and agent_name == "worker_coder":
        p = _merged_pipeline_dict()
        try:
            max_out = int(p.get("codegen_max_output_tokens") or 0)
        except (TypeError, ValueError):
            max_out = 0
    try:
        max_output_tokens = int(max_out) if max_out is not None else 0
    except (TypeError, ValueError):
        max_output_tokens = 0

    return {
        "provider": provider,
        "model": model,
        "max_output_tokens": max_output_tokens,
    }


def get_router_agent_config() -> dict:
    """
    Retrieve the configs for the router agent.

    Falls back to global defaults if no router-specific override is set.

    Returns:
        Dictionary containing 'provider' and 'model' keys
    """
    import agentic.core.config as _cfg

    return _cfg.get_agent_config("router")


def get_agent_max_output_tokens(agent_name: str) -> int:
    """Per-agent max_output_tokens from llm_routing.agents; pipeline fallback for worker_coder."""
    import agentic.core.config as _cfg
    from agentic.core.config.codegen_settings import _pipeline_value

    cfg = _cfg.get_agent_config(agent_name)
    n = int(cfg.get("max_output_tokens") or 0)
    if n > 0:
        return n
    if agent_name == "worker_coder":
        try:
            n = int(_pipeline_value("codegen_max_output_tokens", None) or 16384)
        except (TypeError, ValueError):
            n = 16384
        return max(1024, min(n, 65536))
    return 8192
