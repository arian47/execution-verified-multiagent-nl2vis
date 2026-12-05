#!/usr/bin/env python3
"""where each framework agent reads provider and model, and whether a runner can select codestral-latest without editing framework source.

No API calls. Restores the in-memory config cache. Does not write backend/config.yaml.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"
CONFIG = BACKEND / "config.yaml"

# agent_name values that reach get_agent_config / invoke_llm_sync.
# Orchestrator reads "planner". ProbingWorker reads "worker_coder".
AGENTS = {
    "router": "agentic.core.router.Router.agent_name -> BaseAgent._call_llm",
    "goal_generator": "agentic.agents.goal_generator -> BaseAgent._call_llm",
    "metadata_extraction": "agentic.agents.metadata_extraction -> BaseAgent._call_llm",
    "custom_data_probing": "agentic.agents.custom_data_probing -> BaseAgent._call_llm",
    "data_summarizer": "agentic.agents.data_summarizer -> BaseAgent._call_llm",
    "planner": "agentic.agents.planner and agent_framework.agents.orchestrator -> call_llm",
    "stylist": "agentic.agents.stylist -> BaseAgent._call_llm",
    "chat": "agentic.agents.chat -> BaseAgent._call_llm",
    "retriever": "agentic.agents.retriever -> BaseAgent._call_llm",
    "summarizer": "pipeline_runs.recorder._llm_compact_summary",
    "worker_coder": "agent_framework.agents.worker_coder and probing_worker -> call_llm",
    "synthesizer": "agent_framework.agents.synthesizer and context_budget",
    "ai_coding": "llm_providers.ai_coding (editor, not a pipeline stage)",
}


def check() -> dict:
    sys.path.insert(0, str(BACKEND))
    from agentic.core.config import cache, get_agent_config, resolve_agent_llm_config
    from agentic.core.config.codegen_settings import get_codegen_circuit_breaker_logic_model

    before = CONFIG.read_bytes()
    loaded = cache.load_config()
    routing = loaded["llm_routing"]
    saved = copy.deepcopy(routing)
    before_agents = {}
    try:
        for name in AGENTS:
            cfg = get_agent_config(name)
            resolved = resolve_agent_llm_config(name)
            before_agents[name] = {
                "read": AGENTS[name],
                "provider": cfg.get("provider"),
                "model": cfg.get("model"),
                "resolved_provider": resolved["provider"],
                "resolved_model": resolved["model"],
            }
        routing["default_provider"] = "mistral"
        routing["default_model"] = "codestral-latest"
        routing["agents"] = {}
        selected = True
        after = {}
        for name in AGENTS:
            cfg = get_agent_config(name)
            resolved = resolve_agent_llm_config(name)
            after[name] = {"provider": cfg.get("provider"), "model": cfg.get("model")}
            if cfg.get("provider") != "mistral" or cfg.get("model") != "codestral-latest":
                selected = False
            if resolved["provider"] != "mistral" or resolved["model"] != "codestral-latest":
                selected = False
        logic_model = get_codegen_circuit_breaker_logic_model()
    finally:
        routing.clear()
        routing.update(saved)
        cache.clear_config_cache()
    file_unchanged = CONFIG.read_bytes() == before
    return {
        "runner_side_ok": selected and file_unchanged and logic_model == "",
        "file_unchanged": file_unchanged,
        "needs_framework_source_change": False,
        "method": (
            "After load_config(), set the cached llm_routing.default_provider "
            "and default_model. Per-agent agents: is empty in config.yaml, so "
            "get_agent_config and resolve_agent_llm_config both follow the defaults. "
            "invoke_llm_sync uses that resolution when the caller passes no override. "
            "Do not write config.yaml."
        ),
        "logic_model": logic_model,
        "logic_model_note": (
            "worker_coder sets model_override only when codegen_circuit_breaker_logic_model "
            "is non-empty. It is unset, so that call also uses the cached default."
        ),
        "agents_before": before_agents,
        "agents_after": after,
    }
