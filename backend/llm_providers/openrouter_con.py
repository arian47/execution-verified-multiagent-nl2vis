"""
OpenRouter API connector.

Uses OpenAI-compatible chat completions by default (``OPENROUTER_CLIENT=openai``).
Optional official SDK via ``OPENROUTER_CLIENT=sdk``.

Environment Variables:
    OPENROUTER_API_KEY: Required API key from https://openrouter.ai/keys
    OPENROUTER_BASE_URL: Optional. Defaults to https://openrouter.ai/api/v1
    OPENROUTER_CLIENT: ``openai`` (default) or ``sdk``
    OPENROUTER_HTTP_REFERER: Optional HTTP-Referer header
    OPENROUTER_APP_TITLE: Optional X-Title header (default Execution-Verified NL2Vis)

Model id: backend/config.yaml ``llm_routing`` (e.g. google/gemma-4-31b-it:free).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional

from .base import BaseLLMProvider
from .streaming import combine_openai_message_text, iter_openai_chat_delta_text

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL: str = os.getenv(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
)
DEFAULT_APP_TITLE = "Execution-Verified NL2Vis"


def _use_sdk_client() -> bool:
    return (os.getenv("OPENROUTER_CLIENT") or "openai").strip().lower() == "sdk"


def _openrouter_headers() -> Dict[str, str]:
    headers: Dict[str, str] = {}
    referer = (os.getenv("OPENROUTER_HTTP_REFERER") or "").strip()
    title = (os.getenv("OPENROUTER_APP_TITLE") or DEFAULT_APP_TITLE).strip()
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title
    return headers


def _usage_from_openai(usage: Any) -> Dict[str, int]:
    if not usage:
        return {}
    return {
        "prompt_token_count": getattr(usage, "prompt_tokens", 0) or 0,
        "candidates_token_count": getattr(usage, "completion_tokens", 0) or 0,
        "total_token_count": getattr(usage, "total_tokens", 0) or 0,
    }


class OpenRouterProvider(BaseLLMProvider):
    """OpenRouter provider (OpenAI-compatible API or official SDK)."""

    provider_name = "openrouter"
    api_key_env_var = "OPENROUTER_API_KEY"
    default_model = "google/gemma-4-31b-it:free"

    def __init__(self) -> None:
        super().__init__()
        self._sdk_client = None

    def _validate_config(self) -> None:
        self._api_key = os.getenv("OPENROUTER_API_KEY")
        if not self._api_key:
            logger.error("OpenRouter chosen but OPENROUTER_API_KEY is not set.")
            raise RuntimeError("OpenRouter chosen but OPENROUTER_API_KEY is not set.")

    def _convert_history_to_provider_format(self, history: List[Dict]) -> List[Dict]:
        return self._convert_history_to_openai_format(history)

    def _handle_stream(self, response, stream_callback: Callable[[str], None]) -> tuple:
        full_text: List[str] = []
        usage_metadata: Dict[str, int] = {}
        try:
            if _use_sdk_client():
                for event in response:
                    choices = getattr(event, "choices", None)
                    if choices:
                        delta = getattr(choices[0], "delta", None)
                        if delta is not None:
                            content = getattr(delta, "content", None)
                            if content:
                                stream_callback(content)
                                full_text.append(content)
                    usage = getattr(event, "usage", None)
                    if usage:
                        usage_metadata = _usage_from_openai(usage)
            else:
                for chunk in response:
                    if getattr(chunk, "choices", None) and chunk.choices:
                        for text in iter_openai_chat_delta_text(chunk.choices[0].delta):
                            stream_callback(text)
                            full_text.append(text)
                    if hasattr(chunk, "usage") and chunk.usage:
                        usage_metadata = _usage_from_openai(chunk.usage)
        except Exception as e:
            logger.error("Error processing OpenRouter stream: %s", e)
            if not full_text:
                raise RuntimeError(f"Failed to process OpenRouter response: {e}") from e
        return "".join(full_text), usage_metadata

    def _build_client(self):
        if _use_sdk_client():
            if self._sdk_client is None:
                from openrouter import OpenRouter

                headers = _openrouter_headers()
                kwargs: Dict[str, Any] = {"api_key": self._api_key}
                if headers.get("HTTP-Referer"):
                    kwargs["http_referer"] = headers["HTTP-Referer"]
                if headers.get("X-Title"):
                    kwargs["x_open_router_title"] = headers["X-Title"]
                self._sdk_client = OpenRouter(**kwargs)
            return self._sdk_client

        import openai

        if self._client is None:
            base_url = os.getenv("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL)
            self._client = openai.OpenAI(
                api_key=self._api_key,
                base_url=base_url,
                timeout=180.0,
                default_headers=_openrouter_headers() or None,
            )
        return self._client

    def _make_request_openai(
        self,
        client,
        model: str,
        messages: List[Dict],
        stream: bool,
        **kwargs,
    ):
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
        create_kw: Dict[str, Any] = {"model": model, "messages": messages}
        if response_format is not None:
            create_kw["response_format"] = response_format
        max_output_tokens = kwargs.pop("max_output_tokens", None)
        if max_output_tokens is not None:
            create_kw["max_tokens"] = max_output_tokens
        if kwargs:
            logger.warning(
                "openrouter_con: ignoring unsupported _make_request kwargs: %s",
                sorted(kwargs.keys()),
            )
        return client.chat.completions.create(**create_kw)

    def _make_request_sdk(
        self,
        client,
        model: str,
        messages: List[Dict],
        stream: bool,
        **kwargs,
    ):
        kwargs.pop("response_json_schema", None)
        kwargs.pop("response_mime_type", None)
        kwargs.pop("response_format", None)
        max_output_tokens = kwargs.pop("max_output_tokens", None)
        if kwargs:
            logger.warning(
                "openrouter_con: ignoring unsupported SDK kwargs: %s",
                sorted(kwargs.keys()),
            )
        send_kw: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if max_output_tokens is not None:
            send_kw["max_tokens"] = max_output_tokens
        if stream:
            send_kw["stream_options"] = {"include_usage": True}
        return client.chat.send(**send_kw)

    def _make_request(
        self,
        model: str,
        messages: List[Dict],
        stream: bool,
        stream_callback: Optional[Callable[[str], None]] = None,
        **kwargs,
    ):
        client = self._build_client()
        if _use_sdk_client():
            return self._make_request_sdk(client, model, messages, stream, **kwargs)
        return self._make_request_openai(client, model, messages, stream, **kwargs)

    def _extract_text(self, response) -> str:
        try:
            if _use_sdk_client():
                message = response.choices[0].message
                content = getattr(message, "content", None)
                return content if isinstance(content, str) else str(content or "")
            message = response.choices[0].message
            return combine_openai_message_text(message)
        except (IndexError, AttributeError, TypeError) as e:
            logger.error("Invalid response structure from OpenRouter: %s", e)
            raise RuntimeError("Invalid response from OpenRouter API") from e

    def _extract_usage(self, response) -> Dict:
        return _usage_from_openai(getattr(response, "usage", None))


_openrouter_provider = OpenRouterProvider()


def handle_openrouter_connection(
    prompt: str = None,
    conversation_history: List[Dict] = None,
    model_override: Optional[str] = None,
    stream_callback: Optional[Callable[[str], None]] = None,
    **kwargs,
) -> dict:
    """Handle connection to OpenRouter API."""
    return _openrouter_provider.handle_connection(
        prompt=prompt,
        conversation_history=conversation_history,
        model_override=model_override,
        stream_callback=stream_callback,
        **kwargs,
    )
