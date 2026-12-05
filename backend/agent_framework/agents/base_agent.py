"""
Base classes and typed IO schemas for all agents in the Orchestrator-Worker framework.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from agent_framework.core.llm_router import call_llm


from agent_framework.core.models import SearchReplaceDiff as CodeDiff
class AgentContext(BaseModel):
    """
    Immutable snapshot of the context assigned to an agent.
    Agents only see what is inside this context, enforcing strict isolation.
    """

    agent_id: str
    assigned_files: Dict[str, str] = Field(default_factory=dict)
    language: Literal["python", "javascript"] = "python"
    prompt_overrides: Dict[str, str] = Field(default_factory=dict)
    telemetry: Dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    """
    Standardized typed output from all agents.
    """

    agent_id: str
    status: Literal["success", "failure", "partial"]
    outputs: Dict[str, str] = Field(default_factory=dict)
    diffs: List[CodeDiff] = Field(default_factory=dict)
    reasoning: str = ""
    error: Optional[str] = None
    usage_metadata: Dict[str, Any] = Field(default_factory=dict)
    quality_report: Dict[str, Any] = Field(default_factory=dict)


class BaseAgent(ABC):
    """
    Abstract base class for all Orchestrator-Worker agents.
    """

    @property
    @abstractmethod
    def agent_name(self) -> str:
        """The logical name of the agent, used for fetching config (e.g., 'worker_coder')."""
        pass

    async def call_llm(
        self,
        prompt: str,
        *,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        stream_callback=None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Wrapper around the LLMRouter for this agent.
        """
        return await call_llm(
            prompt,
            agent_name=self.agent_name,
            conversation_history=conversation_history,
            stream_callback=stream_callback,
            **kwargs,
        )

    def extract_json(self, response_text: str) -> Optional[Dict[str, Any]]:
        """
        Safely extract the first JSON object from an LLM response string.
        """
        if not response_text:
            return None

        # Try direct parsing first
        try:
            val = json.loads(response_text)
            if isinstance(val, dict):
                return val
        except json.JSONDecodeError:
            pass

        # Try to find a JSON block enclosed in markdown fences
        import re
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", response_text, re.IGNORECASE)
        if m:
            try:
                val = json.loads(m.group(1).strip())
                if isinstance(val, dict):
                    return val
            except json.JSONDecodeError:
                pass

        # Forward scan for the first decodable object (legacy relaxed logic)
        decoder = json.JSONDecoder()
        for i, c in enumerate(response_text):
            if c == "{":
                try:
                    obj, _ = decoder.raw_decode(response_text, i)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue

        return None
