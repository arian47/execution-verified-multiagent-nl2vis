"""
Chat Agent Module

The Chat Agent handles general Q&A, simple tasks, and conversational requests
that do NOT require the full data visualization pipeline. It is invoked by the
Router when the user's intent is classified as "chat" rather than "visualization".

Unlike the Coder Agent (which generates visualization code), the Chat Agent:
    - Uses a conversational prompt tailored for general questions
    - Accepts conversation history for multi-turn support
    - Does not require goal/plan/style inputs

Class:
    ChatAgent: Main agent class for general Q&A

Agent Name:
    "chat"
"""
import copy
import json
import logging
from typing import Any, Dict, List, Optional

from .base import BaseAgent
from agentic.core.config import get_agent_config, get_chat_structured_json_response
from agentic.prompts.sequence.chat_agent_prompt import CHAT_PROMPT
from agent_framework.utils.provider_schema import build_json_schema_kwargs
from agent_framework.utils.json_schemas import CHAT_AGENT_JSON_SCHEMA

logger = logging.getLogger(__name__)


class ChatAgent(BaseAgent):
    """
    Handles general questions, simple tasks, and conversational requests.
    This agent is the counterpart to the visualization pipeline — it provides
    direct, helpful responses without running the full multi-agent workflow.
    """

    @property
    def agent_name(self) -> str:
        return "chat"

    def _structured_output_kwargs(self, *, streaming: bool = False) -> Dict[str, Any]:
        """Provider-native JSON schema when ``get_chat_structured_json_response()`` is true."""
        if not get_chat_structured_json_response():
            return {}
        prov = (get_agent_config(self.agent_name).get("provider") or "").strip().lower()
        return build_json_schema_kwargs(
            prov,
            copy.deepcopy(CHAT_AGENT_JSON_SCHEMA),
            schema_name="chat_agent_response",
            streaming=streaming,
        )

    def run(
        self,
        user_request: str,
        files: str="",
        history: Optional[List[Dict]]=None,
        provider: str=None,
        model_override: str=None,
        stream_callback=None,
    ) -> dict:
        """
        Generate a conversational response to the user's request.

        Args:
            user_request: The user's natural language request
            files: Optional content from uploaded files
            history: Optional conversation history for multi-turn support
            provider: Optional LLM provider override
            model_override: Optional model name override
            stream_callback: Optional callback for streaming responses

        Returns:
            Parsed dict with keys: reasoning, response, code, programming_languages
        """
        prompt = CHAT_PROMPT.format(
            user_request=user_request,
            files=files or "None",
        )

        try:
            # Prevent poisoning the pipeline's memory by making a shallow copy of history!
            safe_history = list(history) if history is not None else None
            
            structured_kw = self._structured_output_kwargs(streaming=stream_callback is not None)
            raw_response = self._call_llm(
                prompt,
                history=safe_history,
                provider=provider,
                model_override=model_override,
                stream_callback=stream_callback,
                **structured_kw,
            )
        except Exception as e:
            logger.error("LLM error in ChatAgent: %s", e)
            payload = {
                "response": "An error occurred while generating a response.",
                "code": None,
                "programming_languages": None,
            }
            return self._build_envelope(
                status="error",
                payload=payload,
                reasoning="",
                error=str(e),
                legacy_fields={"reasoning": "", **payload},
            )

        try:
            parsed = self._parse_llm_json(raw_response)
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected JSON object", raw_response, 0)

            self._emit_reasoning_stream(parsed, stream_callback)

            payload = {
                "response": parsed.get("response", ""),
                "code": parsed.get("code"),
                "programming_languages": parsed.get("programming_languages"),
            }
            return self._build_envelope(
                status="ok",
                payload=payload,
                reasoning=str(parsed.get("reasoning", "")),
                legacy_fields={"reasoning": str(parsed.get("reasoning", "")), **payload},
            )

        except Exception as e:
            logger.warning("ChatAgent failed to parse JSON response: %s", e)
            payload = {
                "response": (raw_response or "").strip(),
                "code": None,
                "programming_languages": None,
            }
            return self._build_envelope(
                status="fallback",
                payload=payload,
                reasoning="",
                error=str(e),
                legacy_fields={"reasoning": "", **payload},
            )