"""
Google Gemini API Connector Module

This module provides connectivity to Google's Gemini AI models for the data
visualization application. It supports both direct API key authentication and
Google Cloud Vertex AI authentication.

Features:
    - Direct API key authentication (GEMINI_API_KEY)
    - Vertex AI authentication (PROJECT_ID, LOCATION)
    - Streaming responses for real-time feedback
    - Conversation history management

Functions:
    handle_connection: Send messages to LLM and receive responses
    _build_client: Create configured Gemini client
    _validate_config: Validate required environment variables

Environment Variables:
    GEMINI_API_KEY: Direct API key authentication
    PROJECT_ID: Google Cloud project for Vertex AI
    LOCATION: Google Cloud region for Vertex AI
    GEMINI_API_VERSION: API version (e.g., 'v1')

Model id: backend/config.yaml ``llm_routing.default_model`` (or per-agent override).
"""

from google import genai
from google.genai import types
import os
import traceback
import logging
from typing import Optional, List, Dict

from .base import BaseLLMProvider

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)




class GeminiProvider(BaseLLMProvider):
    """Google Gemini LLM provider."""

    provider_name = "gemini"
    api_key_env_var = "GEMINI_API_KEY"
    default_model = "gemini-2.0-flash"

    def _validate_config(self) -> None:
        """Validate Gemini credentials (model comes from config.yaml)."""
        if os.getenv("GEMINI_API_KEY"):
            return

        missing = [k for k, v in (
            ("PROJECT_ID", os.getenv("PROJECT_ID")),
            ("LOCATION", os.getenv("LOCATION")),
            ("GEMINI_API_VERSION", os.getenv("GEMINI_API_VERSION")),
        ) if not v]
        if missing:
            raise RuntimeError(
                f"Missing Gemini configuration. Set GEMINI_API_KEY or Vertex AI vars: {', '.join(missing)}"
            )

    def _build_client(self):
        """Construct and return configured genai.Client instance."""
        if self._client is not None:
            return self._client

        try:
            if os.getenv("GEMINI_API_KEY"):
                self._client = genai.Client(
                    api_key=os.getenv("GEMINI_API_KEY"),
                    http_options=types.HttpOptions(api_version=os.getenv("GEMINI_API_VERSION"))
                )
            else:
                if not all([os.getenv("PROJECT_ID"), os.getenv("LOCATION"), os.getenv("GEMINI_API_VERSION")]):
                    missing = []
                    if not os.getenv("PROJECT_ID"): missing.append("PROJECT_ID")
                    if not os.getenv("LOCATION"): missing.append("LOCATION")
                    if not os.getenv("GEMINI_API_VERSION"): missing.append("GEMINI_API_VERSION")
                    raise RuntimeError(f"Missing Vertex AI configuration: {', '.join(missing)}")

                self._client = genai.Client(
                    vertexai=True,
                    project=os.getenv("PROJECT_ID"),
                    location=os.getenv("LOCATION"),
                    http_options=types.HttpOptions(api_version=os.getenv("GEMINI_API_VERSION")),
                )
            return self._client
        except Exception as e:
            logger.error(f"Failed to build Gemini client: {e}")
            raise

    def _make_request(
        self,
        model: str,
        messages: List[Dict],
        stream: bool,
        stream_callback=None,
        **kwargs
    ):
        client = self._build_client()
        contents = _history_dicts_to_contents(messages)

        cfg_kwargs: dict = {"temperature": 0.7}
        response_json_schema = kwargs.pop("response_json_schema", None)
        response_mime_type = kwargs.pop("response_mime_type", None)
        max_output_tokens = kwargs.pop("max_output_tokens", None)
        if max_output_tokens is not None:
            try:
                cfg_kwargs["max_output_tokens"] = int(max_output_tokens)
            except (TypeError, ValueError):
                pass
        if response_json_schema is not None:
            cfg_kwargs["response_mime_type"] = response_mime_type or "application/json"
            cfg_kwargs["response_json_schema"] = response_json_schema
        if kwargs:
            logger.warning("gemini_con: ignoring unsupported _make_request kwargs: %s", sorted(kwargs.keys()))
        gen_cfg = types.GenerateContentConfig(**cfg_kwargs)

        if stream:
            return client.models.generate_content_stream(
                model=model,
                contents=contents,
                config=gen_cfg,
            )
        else:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=gen_cfg,
            )

    def _extract_text(self, response) -> str:
        text = getattr(response, "text", None)
        if text is None:
            try:
                text = response.results[0].content[0].text
            except (IndexError, AttributeError):
                text = str(response)
        return text

    def _extract_usage(self, response) -> Dict:
        usage_metadata = {}
        if hasattr(response, "usage_metadata"):
            usage = response.usage_metadata
            usage_metadata = {
                "prompt_token_count": getattr(usage, "prompt_token_count", 0),
                "candidates_token_count": getattr(usage, "candidates_token_count", 0),
                "total_token_count": getattr(usage, "total_token_count", 0)
            }
        return usage_metadata


def _history_dicts_to_contents(history: List[Dict]) -> list:
    """Convert list of dicts into types.Content objects for the GenAI SDK."""
    contents = []
    for msg in history:
        parts = [types.Part(text=p["text"]) for p in msg.get("parts", [])]
        contents.append(types.Content(role=msg["role"], parts=parts))
    return contents


def _content_to_dict(content_obj) -> Dict:
    """Convert types.Content-like object or raw dict to plain serializable dict."""
    if isinstance(content_obj, dict):
        return content_obj
    role = getattr(content_obj, "role", "user")
    parts = []
    for p in getattr(content_obj, "parts", []):
        text = getattr(p, "text", str(p))
        parts.append({"text": text})
    return {"role": role, "parts": parts}


_gemini_provider = GeminiProvider()


def handle_connection(
        prompt: str = None,
        conversation_history: List[Dict] = None,
        model_override: Optional[str] = None,
        stream_callback=None,
        **kwargs,
) -> dict:
    """
    Send prompt to the Gemini model with conversation history
    and return the model's textual output along with updated history.

    Args:
        prompt: The new user message.
        conversation_history: List of previous messages in Gemini format.
        model_override: Specific model to use.
        stream_callback: Callback for streaming chunks.

    Returns:
        dict with 'response_text', 'conversation_history', 'usage_metadata'.

    Raises:
        RuntimeError: if configuration is missing or API call fails.
    """
    return _gemini_provider.handle_connection(
        prompt=prompt,
        conversation_history=conversation_history,
        model_override=model_override,
        stream_callback=stream_callback,
        **kwargs,
    )
