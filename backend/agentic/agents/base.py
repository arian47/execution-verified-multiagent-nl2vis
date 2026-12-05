"""
Base Agent Module

This module provides the abstract base class for all agents in the agentic pipeline.
All agents inherit from BaseAgent and implement the required interface.

BaseAgent provides:
    - Common utilities for calling LLM providers
    - Streaming support for real-time responses
    - JSON extraction from LLM responses
    - Error handling and logging

Subclasses must implement:
    - agent_name: Property returning the agent's unique identifier
    - run: Method that executes the agent's specific task

Agents in the pipeline:
    - Router: Determines if request needs visualization or chat
    - Retriever: (optional module; not used in the current pipeline)
    - DataSummarizer: Extracts structure and statistics from uploaded datasets
    - GoalGenerator: Creates structured goal documents from dataset metadata
    - Planner: Creates architectural blueprint
    - Stylist: Defines visual styling rules
    - Coder / WorkerCoder: Generates executable code (Orchestrator-Worker implementation)
    - Syntax: Validates syntax
    - Critic: Evaluates code quality
"""

from abc import ABC, abstractmethod
import json
import logging
import uuid
from typing import Any, Callable, Dict, List, Optional

from common.fenced_content import extract_first_fenced_inner, first_fenced_inner, strip_thought_tags
from common.json_parse import (
    decode_json_relaxed,
    parse_first_json_object,
    parse_llm_json_dict,
    parse_llm_json_payload,
)
from common.text_coerce import coerce_llm_text
from llm_providers.routing import invoke_llm_sync

logger = logging.getLogger(__name__)

# Backward-compatible aliases for existing imports.
_decode_json_relaxed = decode_json_relaxed
_first_fenced_inner = first_fenced_inner
_strip_thought_tags = strip_thought_tags


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the pipeline.

    Provides common utilities for calling the LLM wrapper, including:
        - Prompt validation
        - Provider configuration
        - Streaming response handling
        - Error propagation
    """

    def __init__(self):
        self.last_usage_metadata = {}

    @property
    @abstractmethod
    def agent_name(self) -> str:
        """Name of the agent (e.g., 'planner', 'coder', 'critic')."""
        pass

    @abstractmethod
    def run(self, **kwargs: Any) -> Any:
        """Execute the agent's task. Must be implemented by subclasses."""
        pass

    def _call_llm(
            self, 
            prompt: str, 
            history: Optional[List[Dict]]=None, 
            provider: Optional[str]=None, 
            model_override: Optional[str]=None, 
            stream_callback=None,
            **provider_kwargs: Any,
    ) -> str:
        """
        Helper to call the configured LLM provider via unified config.yaml routing.

        Args:
            prompt: The text prompt instructions.
            history: Optional conversation history buffer.
            provider: Optional per-call provider override.
            model_override: Optional per-call model override.
            stream_callback: Optional callable for streaming chunks

        Returns:
            The raw text response from the model.

        Raises:
            RuntimeError: If the LLM call fails
        """

        # if not prompt is passed or not string can not proceed
        if not prompt or not isinstance(prompt, str):
            logger.error(f"Invalid prompt for agent {self.agent_name}")
            raise ValueError("Prompt must be a non-empty string")

        # If history is not provided, initialize it with an empty list for the LLM call
        history = history if history is not None else []

        try:
            result = invoke_llm_sync(
                agent_name=self.agent_name,
                prompt=prompt,
                conversation_history=history,
                provider_override=provider,
                model_override=model_override,
                stream_callback=stream_callback,
                **provider_kwargs,
            )
        except ValueError as e:
            logger.error(
                "LLM routing failed for agent '%s': %s",
                self.agent_name,
                e,
            )
            raise ValueError(
                f"Unsupported provider for agent '{self.agent_name}': {e}"
            ) from e

        self.last_usage_metadata = result.get("usage_metadata", {})
        return result.get("response_text", "")
    

    def _extract_json_text(self, raw_response: str) -> str:
        """
        Return the best-effort JSON substring: first fenced block inner content,
        else the full string after stripping <thought> blocks.
        """
        body = strip_thought_tags(raw_response or "")
        inner = first_fenced_inner(body)
        if inner is not None:
            return inner
        return body.strip()

    def _parse_llm_json(self, raw_response: str) -> Any:
        """
        Parse a dict or list from an LLM message (thought tags, markdown fences,
        leading prose, or JSON only at the end).

        Raises:
            json.JSONDecodeError: If no valid JSON object/array could be parsed.
        """
        last_err: Optional[Exception] = None
        try:
            return parse_llm_json_payload(raw_response)
        except json.JSONDecodeError as e:
            last_err = e
        snippet = (raw_response or "")[:400]
        logger.warning(
            "JSON parse failed for agent=%s: %s | head=%r",
            self.agent_name,
            last_err,
            snippet,
        )
        if last_err is not None:
            raise last_err
        raise json.JSONDecodeError("Empty or unparseable LLM response", raw_response or "", 0)

    def _emit_reasoning_stream(
        self,
        parsed: dict,
        stream_callback: Optional[Callable[[str], None]],
    ) -> None:
        if not stream_callback:
            return
        reasoning = parsed.get("reasoning", "")
        if reasoning:
            stream_callback(f"<thought>{reasoning}</thought>")

    def _coerce_parsed_text_fields(self, parsed: dict, *keys: str) -> None:
        for key in keys:
            if key in parsed:
                parsed[key] = coerce_llm_text(parsed[key])

    def _build_envelope(
        self,
        *,
        status: str,
        payload: Dict[str, Any],
        reasoning: str = "",
        error: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        legacy_fields: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Standard non-breaking JSON envelope for agent outputs.
        Adds legacy fields at top-level for backward compatibility.
        """
        out: Dict[str, Any] = {
            "status": status,
            "reasoning": reasoning or "",
            "payload": payload or {},
            "error": error,
            "meta": {
                "trace_id": uuid.uuid4().hex,
                "agent_name": self.agent_name,
                **(meta or {}),
            },
        }
        if legacy_fields:
            out.update(legacy_fields)
        return out
