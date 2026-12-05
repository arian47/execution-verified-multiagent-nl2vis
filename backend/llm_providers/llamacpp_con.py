"""
llama.cpp Server API Connector Module

This module provides connectivity to locally running llama.cpp models via the
llama-server OpenAI-compatible API endpoint.

llama.cpp (llama-server) is a local LLM inference engine that offers:
    - Chat completion endpoints (OpenAI-compatible)
    - Streaming support for real-time responses
    - High-performance GGUF model execution on Apple Silicon, CUDA, etc.
    - Support for a wide range of model architectures (LLaMA, Gemma, Mistral, etc.)

The module handles:
    - Client initialization (no API key required)
    - Message format conversion (Gemini format to OpenAI format)
    - Error handling for connection issues and API errors

Environment Variables:
    LLAMACPP_BASE_URL: Optional. Defaults to http://127.0.0.1:8080/v1

Model id: backend/config.yaml ``llm_routing`` (label for loaded GGUF; server model is fixed at startup).

Note:
    This module uses the OpenAI-compatible API endpoint provided by llama-server.
    No API key is required when connecting to a local llama-server instance.
    The model is determined at server startup — you cannot switch models per-request.
    To use a different model, restart llama-server with the desired GGUF file.

Usage:
    # Start llama-server first:
    #   llama-server -hf ggml-org/gemma-4-E2B-it-GGUF
    #   llama-server -m /path/to/model.gguf

    from llm_providers.llamacpp_con import LlamaCppProvider, handle_llamacpp_connection

    provider = LlamaCppProvider()
    result = provider.handle_connection(prompt="Hello", conversation_history=[])

    # Or use the convenience function:
    result = handle_llamacpp_connection(prompt="Hello")
"""

import os
import logging
from typing import Optional, List, Dict, Callable

from .base import BaseLLMProvider


logger = logging.getLogger(__name__)

LLAMACPP_BASE_URL: Optional[str] = os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080/v1")


class LlamaCppProvider(BaseLLMProvider):
    """llama.cpp LLM provider using the OpenAI-compatible API exposed by llama-server."""

    provider_name = "llamacpp"
    api_key_env_var = "LLAMACPP_API_KEY"  # Not required for local llama-server, but respected if set
    default_model = "local-model"

    def _validate_config(self) -> None:
        # llama-server does not require an API key for local usage
        pass

    def _convert_history_to_provider_format(self, history: List[Dict]) -> List[Dict]:
        """Convert Gemini-format history to OpenAI-compatible format for llama-server."""
        return self._convert_history_to_openai_format(history)

    def _handle_stream(self, response, stream_callback: Callable[[str], None]) -> tuple:
        """Handle llama-server streaming response (OpenAI-compatible SSE)."""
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
            logger.error(f"Error processing llama-server stream: {e}")
            if not full_text:
                raise RuntimeError(f"Failed to process llama-server response: {e}") from e
        return "".join(full_text), usage_metadata

    def _build_client(self):
        import openai
        if self._client is None:
            base_url = os.getenv("LLAMACPP_BASE_URL", LLAMACPP_BASE_URL)
            api_key = os.getenv("LLAMACPP_API_KEY", "llamacpp")  # llama-server ignores api key but OpenAI client requires one
            self._client = openai.OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=180.0  # Longer timeout for local models (first prompt can be slow)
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
                logger.warning("llamacpp_con: ignoring unsupported _make_request kwargs: %s", sorted(kwargs.keys()))
            return client.chat.completions.create(**create_kw)

    def _extract_text(self, response) -> str:
        try:
            return response.choices[0].message.content
        except (IndexError, AttributeError) as e:
            logger.error(f"Invalid response structure from llama-server: {e}")
            raise RuntimeError("Invalid response from llama-server API") from e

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

_llamacpp_provider = LlamaCppProvider()


def handle_llamacpp_connection(
        prompt: str = None,
        conversation_history: List[Dict] = None,
        model_override: Optional[str] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        **kwargs,
) -> dict:
    """
    Handle connection to local llama-server API.

    Args:
        prompt: The user message (appended to history).
        conversation_history: List of conversation messages in Gemini format.
        model_override: Optional model name override (label only — llama-server
                        uses whatever model was loaded at startup).
        stream_callback: Optional callback for streaming responses.

    Returns:
        dict: Contains 'response_text', 'conversation_history', and 'usage_metadata'

    Raises:
        RuntimeError: If API call fails
    """
    return _llamacpp_provider.handle_connection(
        prompt=prompt,
        conversation_history=conversation_history,
        model_override=model_override,
        stream_callback=stream_callback,
        **kwargs,
    )
