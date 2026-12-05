"""
LLMRouter module for the Orchestrator-Worker framework.

Wraps synchronous LLM dispatch in asyncio.to_thread for worker agents.
All routing reads backend/config.yaml via llm_providers.routing.invoke_llm_sync.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, List, Optional

from llm_providers.routing import invoke_llm_sync

logger = logging.getLogger(__name__)


async def call_llm(
    prompt: str,
    *,
    agent_name: str,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    stream_callback: Optional[Callable[[str], None]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Async interface to the LLM providers.

    Looks up provider and model from config.yaml for ``agent_name``, then dispatches
    via a thread pool so the event loop is not blocked.
    """
    clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}

    def _sync_call() -> Dict[str, Any]:
        return invoke_llm_sync(
            agent_name=agent_name,
            prompt=prompt,
            conversation_history=conversation_history,
            stream_callback=stream_callback,
            **clean_kwargs,
        )

    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _sync_call)
    except RuntimeError:
        return _sync_call()
