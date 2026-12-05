"""
Ollama API Connector Module

This module provides connectivity to locally running Ollama models as an
OpenAI-compatible API endpoint.

Ollama is a local LLM runtime that offers:
    - Chat completion endpoints (OpenAI-compatible)
    - Streaming support for real-time responses
    - A wide variety of open-source models

The module handles:
    - Client initialization with optional API key
    - Message format conversion (Gemini format to OpenAI format)
    - Error handling for connection issues and API errors

Environment Variables:
    OLLAMA_BASE_URL: Optional. Defaults to http://localhost:11434/v1

Model id: backend/config.yaml ``llm_routing`` (not .env).

Note:
    This module uses the OpenAI-compatible API endpoint provided by Ollama.
    No API key is required when connecting to a local Ollama instance.
"""

import os
import logging
from typing import Optional, List, Dict, Callable

from .base import BaseLLMProvider


logger = logging.getLogger(__name__)

OLLAMA_BASE_URL: Optional[str] = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")


class OllamaProvider(BaseLLMProvider):
    """Ollama LLM provider using OpenAI-compatible API."""

    provider_name = "ollama"
    api_key_env_var = "OLLAMA_API_KEY"  # Not required for local Ollama, but respected if set
    default_model = "llama3"

    def _validate_config(self) -> None:
        # Ollama does not require an API key for local usage
        pass

    def _convert_history_to_provider_format(self, history: List[Dict]) -> List[Dict]:
        """Convert Gemini-format history to OpenAI-compatible format for Ollama."""
        return self._convert_history_to_openai_format(history)

    def _handle_stream(self, response, stream_callback: Callable[[str], None]) -> tuple:
        """Handle Ollama streaming response."""
        full_text = []
        usage_metadata = {}
        try:
            for chunk in response:
                if getattr(chunk, "choices", None) and chunk.choices:
                    delta_content = getattr(chunk.choices[0].delta, "content", "")
                    if delta_content:
                        stream_callback(delta_content)
                        full_text.append(delta_content)
                if hasattr(chunk, "usage") and chunk.usage:
                    usage = chunk.usage
                    usage_metadata = {
                        "prompt_token_count": getattr(usage, "prompt_tokens", 0),
                        "candidates_token_count": getattr(usage, "completion_tokens", 0),
                        "total_token_count": getattr(usage, "total_tokens", 0)
                    }
        except Exception as e:
            logger.error(f"Error processing Ollama stream: {e}")
            if not full_text:
                raise RuntimeError(f"Failed to process Ollama response: {e}") from e
        return "".join(full_text), usage_metadata

    def _build_client(self):
        import openai
        if self._client is None:
            self._client = openai.OpenAI(
                base_url=OLLAMA_BASE_URL,
                api_key=self._api_key or "ollama",  # Ollama ignores api key but OpenAI client requires one
                timeout=120.0
            )
        return self._client

    def _make_request(
        self,
        model: str,
        messages: List[Dict],
        stream: bool,
        stream_callback: Optional[Callable[[str], None]] = None,
        **kwargs
    ):
        client = self._build_client()

        if stream:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True}
            )
        else:
            kwargs.pop("response_json_schema", None)
            response_format = kwargs.pop("response_format", None)
            create_kw: Dict = {"model": model, "messages": messages}
            if response_format is not None:
                create_kw["response_format"] = response_format
            if kwargs:
                logger.warning("ollama_con: ignoring unsupported _make_request kwargs: %s", sorted(kwargs.keys()))
            return client.chat.completions.create(**create_kw)

    def _extract_text(self, response) -> str:
        try:
            return response.choices[0].message.content
        except (IndexError, AttributeError) as e:
            logger.error(f"Invalid response structure from Ollama: {e}")
            raise RuntimeError("Invalid response from Ollama API") from e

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


# ─── Module-level convenience function ─────────────────────────────────

_ollama_provider = OllamaProvider()


def handle_ollama_connection(
        prompt: str = None,
        conversation_history: List[Dict] = None,
        model_override: Optional[str] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        **kwargs,
) -> dict:
    """
    Handle connection to local Ollama API.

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
    return _ollama_provider.handle_connection(
        prompt=prompt,
        conversation_history=conversation_history,
        model_override=model_override,
        stream_callback=stream_callback,
        **kwargs,
    )
