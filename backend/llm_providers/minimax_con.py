"""
MiniMax API Connector Module

This module provides connectivity to the MiniMax AI API.

MiniMax is an alternative LLM provider that offers:
    - Chat completion endpoints
    - Streaming support for real-time responses
    - Reasoning split capabilities

The module handles:
    - Client initialization with API key
    - Message format conversion (Gemini format to OpenAI format)
    - Error handling for rate limits, connection issues, and API errors

Environment Variables:
    MINIMAX_API_KEY: Required API key for MiniMax service

Note:
    This module uses the OpenAI-compatible API endpoint at https://api.minimax.io/v1
"""

import os
import logging
from typing import Optional, List, Dict, Callable
import openai
from openai import APIError, RateLimitError, APIConnectionError

from .base import BaseLLMProvider
from .streaming import combine_openai_message_text, iter_openai_chat_delta_text


logger = logging.getLogger(__name__)

# these are not optional values
# MINIMAX_API_KEY: Optional[str] = os.getenv("MINIMAX_API_KEY")
# MINIMAX_URL: Optional[str] = os.getenv("MINIMAX_URL")
# MINIMAX_MODEL: Optional[str] = os.getenv("MINIMAX_MODEL")
# MINIMAX_PROVIDER_NAME: Optional[str] = os.getenv("MINIMAX_PROVIDER_NAME")


class MiniMaxProvider(BaseLLMProvider):
    """MiniMax LLM provider using OpenAI-compatible API."""

    # provider_name = "minimax"
    def _validate_config(self) -> None:
        self.provider_name = os.getenv("MINIMAX_PROVIDER_NAME", "minimax")
        self.api_key = os.getenv("MINIMAX_API_KEY")
        self.model_url = os.getenv("MINIMAX_URL", "https://api.minimax.chat/v1")

        if not self.api_key or not self.model_url:
            logger.error("MiniMax chosen but MINIMAX_API_KEY or MINIMAX_URL is missing.")
            raise RuntimeError("MiniMax chosen but MINIMAX_API_KEY is not set.")

    def _build_client(self):
        if self._client is None:
            try:
                import openai
                self._client = openai.OpenAI(
                    api_key=self.api_key,
                    base_url=self.model_url,
                    timeout=180.0
                )
            except Exception as e:
                logger.error(f"Failed to initialize MiniMax client: {e}")
                raise RuntimeError(f"Failed to initialize MiniMax client: {e}") from e
        return self._client

    def _make_request(self, model: str, messages: List[Dict], stream: bool,
        stream_callback: Optional[Callable[[str], None]] = None, **kwargs):
        client = self._build_client()
        reasoning_split = kwargs.pop("reasoning_split", True)
        self._include_reasoning_in_response = bool(reasoning_split)
        extra_body = {"reasoning_split": bool(reasoning_split)}
        # Forward provider-agnostic extras from BaseAgent (Gemini uses response_json_schema; strip here).
        kwargs.pop("response_json_schema", None)
        kwargs.pop("response_mime_type", None)
        response_format = kwargs.pop("response_format", None)
        configured_max = kwargs.pop("max_output_tokens", None)
        if kwargs:
            logger.warning("MiniMax: ignoring unsupported _make_request kwargs: %s", sorted(kwargs.keys()))

        # Estimate prompt tokens (roughly length of all message content / 4)
        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
        estimated_tokens = int(total_chars / 3.5)
        
        # MiniMax has a strict context limit (e.g. 8192). max_tokens + prompt_tokens <= limit.
        context_limit = 8192
        try:
            configured_cap = int(configured_max) if configured_max is not None else 0
        except (TypeError, ValueError):
            configured_cap = 0
        default_cap = 4096 if configured_cap <= 0 else min(configured_cap, 65536)
        calculated_max_tokens = max(1024, min(default_cap, context_limit - estimated_tokens))

        create_kwargs = {
            "model": model,
            "messages": messages,
            "extra_body": extra_body,
            "max_tokens": calculated_max_tokens,
        }
        if response_format is not None:
            create_kwargs["response_format"] = response_format

        if stream:
            temp = client.chat.completions.create(
                **create_kwargs,
                stream=True,
                stream_options={"include_usage": True}
            )
            
        else:
            temp = client.chat.completions.create(**create_kwargs)

        return temp

    def _extract_text(self, response) -> str:
        include_reasoning = getattr(self, "_include_reasoning_in_response", True)
        try:
            message = response.choices[0].message
            return combine_openai_message_text(
                message,
                include_reasoning=include_reasoning,
            )
        except Exception as e:
            logger.error(f"Invalid response structure from MiniMax: {e}")
            raise RuntimeError("Invalid response from MiniMax API") from e

    def _extract_usage(self, response) -> Dict:
        usage_metadata = {}
        if hasattr(response, "usage") and response.usage:
            usage = response.usage
            usage_metadata = {
                "prompt_token_count": getattr(usage, "prompt_tokens", 0),
                "candidates_token_count": getattr(usage, "completion_tokens", 0),
                "total_token_count": getattr(usage, "total_tokens", 0)
            }
        return usage_metadata

    def _convert_history_to_provider_format(self, history: List[Dict]) -> List[Dict]:
        """Convert Gemini-format history to OpenAI-compatible format for MiniMax."""
        return self._convert_history_to_openai_format(history)

    def _handle_stream(self, response, stream_callback: Callable[[str], None]) -> tuple:
        """Handle MiniMax streaming response."""
        include_reasoning = getattr(self, "_include_reasoning_in_response", True)
        full_text = []
        usage_metadata = {}
        try:
            for chunk in response:
                if getattr(chunk, "choices", None) and chunk.choices:
                    for text in iter_openai_chat_delta_text(
                        chunk.choices[0].delta,
                        include_reasoning=include_reasoning,
                    ):
                        stream_callback(text)
                        full_text.append(text)
                if hasattr(chunk, "usage") and chunk.usage:
                    usage = chunk.usage
                    usage_metadata = {
                        "prompt_token_count": getattr(usage, "prompt_tokens", 0),
                        "candidates_token_count": getattr(usage, "completion_tokens", 0),
                        "total_token_count": getattr(usage, "total_tokens", 0)
                    }
        except Exception as e:
            logger.error(f"Error processing MiniMax stream: {e}")
            if not full_text:
                raise RuntimeError(f"Failed to process MiniMax response: {e}") from e
        return "".join(full_text), usage_metadata


# ─── Module-level convenience function ─────────────────────────────────

_minimax_provider = MiniMaxProvider()


def handle_minimax_connection(
        prompt: str,
        conversation_history: List[Dict] = [],
        model_override: Optional[str] = None,
        stream_callback=None,
        **kwargs,
) -> dict:
    """
    Handle connection to MiniMax API.

    Args:
        prompt: The user message (appended to history).
        conversation_history: List of conversation messages in Gemini format.
        model_override: Optional model name override.
        stream_callback: Optional callback for streaming responses.

    Returns:
        dict: Contains 'response_text', 'conversation_history', and 'usage_metadata'

    Raises:
        RuntimeError: If API call fails
    """
    return _minimax_provider.handle_connection(
        prompt=prompt,
        conversation_history=conversation_history,
        model_override=model_override,
        stream_callback=stream_callback,
        **kwargs,
    )
