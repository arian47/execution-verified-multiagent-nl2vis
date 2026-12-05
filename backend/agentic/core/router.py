"""
Router Agent Module

The Router Agent is the entry point for the agentic pipeline. It analyzes the
user's request and uploaded files to determine the appropriate processing path:

    - visualization: Full pipeline for data visualization (no dataset uploaded)
    - chat: Direct response via Chat Agent (for general questions)
    - dataset_with_goal: Dataset uploaded WITH a specific visualization goal
    - dataset_explore: Dataset uploaded WITHOUT a specific goal (auto-generate goals)

This routing decision ensures each scenario gets the most efficient processing
path with the right agents activated.

Class:
    RouterAgent: Main routing agent class

Agent Name:
    "router"

Returns:
    String: "visualization", "chat", "dataset_with_goal", or "dataset_explore"
"""
import json
from typing import Any, Dict, List

from agentic.agents.base import BaseAgent
from agentic.prompts.sequence.router_agent_prompt import ROUTER_AGENT_PROMPT

VALID_INTENTS = {
    "visualization", 
    "chat", 
    "dataset_with_goal", 
    "dataset_explore"
}


class RouterAgent(BaseAgent):
    """
    The Router Agent determines the appropriate processing path based on
    the user's request and whether data files are uploaded.

    It classifies into 4 intents:
        - visualization: Create a viz without any uploaded dataset
        - chat: General Q&A, explanations, debugging
        - dataset_with_goal: Dataset uploaded + specific viz request
        - dataset_explore: Dataset uploaded + no specific goal
    """

    @property
    def agent_name(self) -> str:
        return "router"

    def run(
        self,
        user_request: str,
        files: List[Dict[str, Any]] = None,
        provider: str = None,
        model_override: str = None,
        stream_callback=None,
        *,
        conversation_summary: str = "",
        has_prior_visualization: bool = False,
        last_intent: str = "",
    ) -> str:
        """
        Analyze the request and uploaded files to determine the processing path.

        Args:
            user_request: The user's natural language request
            files: Optional list of uploaded file dicts with 'name' and 'content'
            provider: Optional LLM provider override
            model_override: Optional model name override
            stream_callback: Optional callback for streaming responses

        Returns:
            One of: "visualization", "chat", "dataset_with_goal", "dataset_explore"
        """
        has_data_files = self._has_data_files(files or [])

        # Short-circuit if no explicit user request is provided
        stripped_request = (user_request or "").strip()
        if not stripped_request:
            return "dataset_explore" if has_data_files else "chat"

        prompt = ROUTER_AGENT_PROMPT.format(
            user_request=stripped_request,
            has_data_files="Yes" if has_data_files else "No",
            conversation_summary=(conversation_summary or "").strip() or "(none)",
            has_prior_visualization="Yes" if has_prior_visualization else "No",
            last_intent=(last_intent or "").strip() or "(none)",
        )

        raw_response = self._call_llm(
            prompt,
            provider=provider,
            model_override=model_override,
            stream_callback=stream_callback,
        ).strip()

        # Parse structured JSON response
        try:
            parsed = self._parse_llm_json(raw_response)
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected JSON object", raw_response, 0)

            self._emit_reasoning_stream(parsed, stream_callback)

            intent = parsed.get("intent", "visualization")

            # Validate intent is a known value
            if intent not in VALID_INTENTS:
                # intent = "dataset_with_goal" if has_data_files else "visualization"
                intent = "dataset_with_goal" if has_data_files else "chat"

            # Validate: dataset intents require data files
            if intent in ("dataset_with_goal", "dataset_explore") and not has_data_files:
                # intent = "visualization" if intent == "dataset_with_goal" else "chat"
                intent = "visualization"

            return intent

        except Exception:
            # Safe default: if files present assume dataset_with_goal, otherwise visualization
            return "dataset_with_goal" if has_data_files else "visualization"

    @staticmethod
    def _has_data_files(files: List[Dict[str, Any]]) -> bool:
        """True if any attachment has a non-empty name (inline content or on-disk upload)."""
        for f in files or []:
            if not isinstance(f, dict):
                continue
            name = str(f.get("name", "")).strip()
            if not name:
                continue
            if f.get("on_disk"):
                return True
            if "content" in f:
                return True
        return False