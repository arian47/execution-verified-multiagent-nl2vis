"""
Anthropic (Claude) API connector.

Uses the official ``anthropic`` Python SDK Messages API (native format), not the
OpenAI-compatible shim, so streaming, system prompts, and usage map cleanly.

Environment Variables:
    ANTHROPIC_API_KEY: Required API key from https://console.anthropic.com/settings/keys
    ANTHROPIC_BASE_URL: Optional. Override the API base URL (proxies/gateways).

Model id: backend/config.yaml ``llm_routing`` (e.g. claude-sonnet-4-5, claude-opus-4-8).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional

from .base import BaseLLMProvider

logger = logging.getLogger(__name__)

# Anthropic requires an explicit max_tokens on every request.
DEFAULT_MAX_TOKENS = 4096


def _normalize_anthropic_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Coerce OpenAI-style messages into a valid Anthropic message list.

    Anthropic requires: roles limited to user/assistant, non-empty content, and no
    two consecutive messages with the same role. We merge consecutive same-role
    turns and drop empties so malformed history can't 400 the request.
    """
    normalized: List[Dict[str, Any]] = []
    for msg in messages:
        role = "assistant" if msg.get("role") == "assistant" else "user"
        content = msg.get("content")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        if not content.strip():
            continue
        if normalized and normalized[-1]["role"] == role:
            normalized[-1]["content"] += "\n\n" + content
        else:
            normalized.append({"role": role, "content": content})
    # Anthropic requires the first message to be from the user.
    while normalized and normalized[0]["role"] != "user":
        normalized.pop(0)
    return normalized


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude provider (native Messages API)."""

    provider_name = "anthropic"
    api_key_env_var = "ANTHROPIC_API_KEY"
    default_model = "claude-sonnet-4-5"

    def _validate_config(self) -> None:
        self._api_key = os.getenv("ANTHROPIC_API_KEY")
        if not self._api_key:
            logger.error("Anthropic chosen but ANTHROPIC_API_KEY is not set.")
            raise RuntimeError("Anthropic chosen but ANTHROPIC_API_KEY is not set.")

    def _build_client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise RuntimeError(
                    "The 'anthropic' package is required for the Claude provider. "
                    "Install it with `pip install anthropic`."
                ) from exc

            kwargs: Dict[str, Any] = {"api_key": self._api_key, "timeout": 180.0}
            base_url = (os.getenv("ANTHROPIC_BASE_URL") or "").strip()
            if base_url:
                kwargs["base_url"] = base_url
            self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def _convert_history_to_provider_format(self, history: List[Dict]) -> List[Dict]:
        return _normalize_anthropic_messages(
            self._convert_history_to_openai_format(history)
        )

    def _make_request(
        self,
        model: str,
        messages: List[Dict],
        stream: bool,
        stream_callback: Optional[Callable[[str], None]] = None,
        **kwargs,
    ):
        client = self._build_client()

        # Drop kwargs meant for other providers' structured-output paths.
        kwargs.pop("response_json_schema", None)
        kwargs.pop("response_mime_type", None)
        kwargs.pop("response_format", None)
        kwargs.pop("reasoning_split", None)

        try:
            max_tokens = int(kwargs.pop("max_output_tokens", None) or DEFAULT_MAX_TOKENS)
        except (TypeError, ValueError):
            max_tokens = DEFAULT_MAX_TOKENS
        max_tokens = max(1, max_tokens)

        system = kwargs.pop("system", None)
        temperature = kwargs.pop("temperature", None)

        if kwargs:
            logger.warning(
                "anthropic_con: ignoring unsupported _make_request kwargs: %s",
                sorted(kwargs.keys()),
            )

        create_kw: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if system:
            create_kw["system"] = system
        if temperature is not None:
            create_kw["temperature"] = temperature
        if stream:
            create_kw["stream"] = True

        return client.messages.create(**create_kw)

    def _handle_stream(self, response, stream_callback: Callable[[str], None]) -> tuple:
        full_text: List[str] = []
        input_tokens = 0
        output_tokens = 0
        try:
            for event in response:
                event_type = getattr(event, "type", "")
                if event_type == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    text = getattr(delta, "text", "") if delta is not None else ""
                    if text:
                        stream_callback(text)
                        full_text.append(text)
                elif event_type == "message_start":
                    message = getattr(event, "message", None)
                    usage = getattr(message, "usage", None)
                    if usage:
                        input_tokens = getattr(usage, "input_tokens", 0) or input_tokens
                elif event_type == "message_delta":
                    usage = getattr(event, "usage", None)
                    if usage:
                        output_tokens = getattr(usage, "output_tokens", 0) or output_tokens
        except Exception as e:
            logger.error("Error processing Anthropic stream: %s", e)
            if not full_text:
                raise RuntimeError(f"Failed to process Anthropic response: {e}") from e

        usage_metadata = {
            "prompt_token_count": input_tokens,
            "candidates_token_count": output_tokens,
            "total_token_count": input_tokens + output_tokens,
        }
        return "".join(full_text), usage_metadata

    def _extract_text(self, response) -> str:
        try:
            blocks = getattr(response, "content", None) or []
            parts = [
                getattr(block, "text", "")
                for block in blocks
                if getattr(block, "type", "") == "text"
            ]
            return "".join(parts)
        except (AttributeError, TypeError) as e:
            logger.error("Invalid response structure from Anthropic: %s", e)
            raise RuntimeError("Invalid response from Anthropic API") from e

    def _extract_usage(self, response) -> Dict:
        usage = getattr(response, "usage", None)
        if not usage:
            return {}
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        return {
            "prompt_token_count": input_tokens,
            "candidates_token_count": output_tokens,
            "total_token_count": input_tokens + output_tokens,
        }


_anthropic_provider = AnthropicProvider()


def handle_anthropic_connection(
    prompt: str = None,
    conversation_history: List[Dict] = None,
    model_override: Optional[str] = None,
    stream_callback: Optional[Callable[[str], None]] = None,
    **kwargs,
) -> dict:
    """Handle connection to the Anthropic (Claude) API."""
    return _anthropic_provider.handle_connection(
        prompt=prompt,
        conversation_history=conversation_history,
        model_override=model_override,
        stream_callback=stream_callback,
        **kwargs,
    )
