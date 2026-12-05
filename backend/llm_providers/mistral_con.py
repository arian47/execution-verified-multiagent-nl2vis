"""
Mistral AI API connector.

Uses the OpenAI-compatible chat completions API at https://api.mistral.ai/v1.
Get an API key at https://console.mistral.ai/

Environment Variables:
    MISTRAL_API_KEY: Required API key from Mistral AI
    MISTRAL_BASE_URL: Optional. Defaults to https://api.mistral.ai/v1

Model id: backend/config.yaml ``llm_routing`` (e.g. codestral-latest).
See https://docs.mistral.ai/models/overview
"""

from __future__ import annotations

import logging
import os
from typing import Callable, Dict, List, Optional

from .base import BaseLLMProvider
from .streaming import combine_openai_message_text, iter_openai_chat_delta_text

logger = logging.getLogger(__name__)

MISTRAL_BASE_URL: str = os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1")


class MistralProvider(BaseLLMProvider):
    """Mistral AI provider using OpenAI-compatible chat completions."""

    provider_name = "mistral"
    api_key_env_var = "MISTRAL_API_KEY"
    default_model = "codestral-latest"

    def _validate_config(self) -> None:
        self._api_key = os.getenv("MISTRAL_API_KEY")
        if not self._api_key:
            logger.error("Mistral chosen but MISTRAL_API_KEY is not set.")
            raise RuntimeError("Mistral chosen but MISTRAL_API_KEY is not set.")

    def _convert_history_to_provider_format(self, history: List[Dict]) -> List[Dict]:
        return self._convert_history_to_openai_format(history)

    def _handle_stream(self, response, stream_callback: Callable[[str], None]) -> tuple:
        full_text: List[str] = []
        usage_metadata: Dict[str, int] = {}
        try:
            for chunk in response:
                if getattr(chunk, "choices", None) and chunk.choices:
                    for text in iter_openai_chat_delta_text(chunk.choices[0].delta):
                        stream_callback(text)
                        full_text.append(text)
                if hasattr(chunk, "usage") and chunk.usage:
                    usage = chunk.usage
                    usage_metadata = {
                        "prompt_token_count": getattr(usage, "prompt_tokens", 0),
                        "candidates_token_count": getattr(usage, "completion_tokens", 0),
                        "total_token_count": getattr(usage, "total_tokens", 0),
                    }
        except Exception as e:
            logger.error("Error processing Mistral stream: %s", e)
            if not full_text:
                raise RuntimeError(f"Failed to process Mistral response: {e}") from e
        return "".join(full_text), usage_metadata

    def _build_client(self):
        import openai

        if self._client is None:
            base_url = os.getenv("MISTRAL_BASE_URL", MISTRAL_BASE_URL)
            self._client = openai.OpenAI(
                api_key=self._api_key,
                base_url=base_url,
                timeout=180.0,
            )
        return self._client

    def _make_request(
        self,
        model: str,
        messages: List[Dict],
        stream: bool,
        stream_callback: Optional[Callable[[str], None]] = None,
        **kwargs,
    ):
        client = self._build_client()

        if stream:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
            )

        kwargs.pop("response_json_schema", None)
        kwargs.pop("response_mime_type", None)
        response_format = kwargs.pop("response_format", None)
        create_kw: Dict = {"model": model, "messages": messages}
        if response_format is not None:
            create_kw["response_format"] = response_format
        max_output_tokens = kwargs.pop("max_output_tokens", None)
        if max_output_tokens is not None:
            create_kw["max_tokens"] = max_output_tokens
        if kwargs:
            logger.warning(
                "mistral_con: ignoring unsupported _make_request kwargs: %s",
                sorted(kwargs.keys()),
            )
        return client.chat.completions.create(**create_kw)

    def _extract_text(self, response) -> str:
        try:
            message = response.choices[0].message
            return combine_openai_message_text(message)
        except (IndexError, AttributeError) as e:
            logger.error("Invalid response structure from Mistral: %s", e)
            raise RuntimeError("Invalid response from Mistral API") from e

    def _extract_usage(self, response) -> Dict:
        usage_metadata: Dict[str, int] = {}
        if hasattr(response, "usage") and response.usage:
            usage = response.usage
            usage_metadata = {
                "prompt_token_count": getattr(usage, "prompt_tokens", 0),
                "candidates_token_count": getattr(usage, "completion_tokens", 0),
                "total_token_count": getattr(usage, "total_tokens", 0),
            }
        return usage_metadata


_mistral_provider = MistralProvider()


def handle_mistral_connection(
    prompt: str = None,
    conversation_history: List[Dict] = None,
    model_override: Optional[str] = None,
    stream_callback: Optional[Callable[[str], None]] = None,
    **kwargs,
) -> dict:
    """Handle connection to Mistral AI API."""
    return _mistral_provider.handle_connection(
        prompt=prompt,
        conversation_history=conversation_history,
        model_override=model_override,
        stream_callback=stream_callback,
        **kwargs,
    )
