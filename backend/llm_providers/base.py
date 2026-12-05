"""
Base LLM Provider Module

This module provides an abstract base class for LLM providers, encapsulating
common functionality shared across different LLM backends (Gemini, MiniMax, Ollama, etc.).

Common features:
    - Environment variable loading via dotenv
    - Conversation history management (Gemini format internally)
    - Streaming response handling (via _handle_stream)
    - Usage metadata extraction
    - Error handling and logging

Subclasses must implement:
    - provider_name: str - unique identifier for the provider
    - api_key_env_var: str - name of the environment variable for the API key
    - default_model: str - default model to use
    - _validate_config(): Validate provider-specific configuration
    - _build_client(): Create and return the API client
    - _make_request(): Make the actual API call (streaming or non-streaming)
    - _extract_text(): Extract text response from provider result
    - _extract_usage(): Extract usage metadata from provider result
    - _convert_history_to_provider_format(): Convert Gemini format to provider format
    - _handle_stream(): Process streaming response chunks

Supported providers:
    - Gemini: Google Gemini AI (native Gemini format)
    - MiniMax: MiniMax AI (OpenAI-compatible format)
    - Ollama: Local LLM server (OpenAI-compatible format)
    - OpenRouter: OpenRouter API (OpenAI-compatible or official SDK)

Model ids are resolved from backend/config.yaml (``llm_routing``). API keys and
base URLs come from environment variables only.
"""

from abc import ABC, abstractmethod
import os
import logging
from typing import Optional, List, Dict, Callable
from env_loader import load_project_dotenv

load_project_dotenv()

logger = logging.getLogger(__name__)


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""

    # Subclasses should override these
    provider_name: str = ""
    api_key_env_var: str = ""
    default_model: str = ""

    def __init__(self):
        # self._api_key: Optional[str] = os.getenv(self.api_key_env_var)
        self._client = None

    # ─── Configuration ────────────────────────────────────────────────

    @abstractmethod
    def _validate_config(self) -> None:
        """
        Validate that required configuration is present.
        Should raise RuntimeError if validation fails.
        """
        pass

    @abstractmethod
    def _build_client(self):
        """
        Build and return the API client instance.
        May be called multiple times; implement caching if needed.
        """
        pass

    # ─── Request handling ──────────────────────────────────────────────

    @abstractmethod
    def _make_request(
        self,
        model: str,
        messages: List[Dict],
        stream: bool,
        stream_callback: Optional[Callable[[str], None]] = None,
        **kwargs
    ):
        """
        Make the actual API request to the LLM.

        Args:
            model: Model identifier string
            messages: List of message dicts in provider format
            stream: Whether to use streaming
            stream_callback: Callback for streaming chunks
            **kwargs: Additional provider-specific arguments

        Returns:
            Provider-specific response object (parsed based on stream param)
        """
        pass

    @abstractmethod
    def _extract_text(self, response) -> str:
        """Extract text content from a non-streaming response."""
        pass

    @abstractmethod
    def _extract_usage(self, response) -> Dict:
        """Extract usage metadata from the response."""
        pass

    # ─── History conversion helpers ──────────────────────────────────

    def _convert_history_to_provider_format(self, history: List[Dict]) -> List[Dict]:
        """
        Convert internal Gemini-format history to provider-specific format.

        Override this in subclasses to handle provider-specific message formats.
        Default implementation returns history as-is (Gemini format).

        Gemini format (internal standard):
            [{"role": "user", "parts": [{"text": "..."}]}]

        OpenAI-compatible format (MiniMax, Ollama, etc.):
            [{"role": "user", "content": "..."}]

        Args:
            history: Messages in internal Gemini format

        Returns:
            Messages in provider-specific format
        """
        return history

    @staticmethod
    def _convert_history_to_openai_format(history: List[Dict]) -> List[Dict]:
        """Convert Gemini-format history to OpenAI-compatible format."""
        messages = []
        for msg in history:
            role = "assistant" if msg.get("role") == "model" else msg.get("role", "user")
            text_parts = [p.get("text", "") for p in msg.get("parts", [])]
            content = "".join(text_parts)
            messages.append({"role": role, "content": content})
        return messages

    @staticmethod
    def _append_to_history(history: List[Dict], role: str, text: str) -> None:
        """Append a message to the conversation history in Gemini format."""
        history.append({
            "role": role,
            "parts": [{"text": text}]
        })

    # ─── Streaming ────────────────────────────────────────────────────

    def _handle_stream(self, response, stream_callback: Callable[[str], None]) -> tuple:
        """
        Process a streaming response and yield chunks via callback.

        Default implementation works for Gemini-style streaming.
        Override for provider-specific streaming behavior.

        Args:
            response: Streaming response object from provider
            stream_callback: Callback to receive each text chunk

        Returns:
            tuple of (full_text: str, usage_metadata: dict)
        """
        full_text = []
        usage_metadata = {}

        for chunk in response:
            text_chunk = getattr(chunk, "text", "")
            if text_chunk:
                stream_callback(text_chunk)
                full_text.append(text_chunk)

            if hasattr(chunk, "usage_metadata") and chunk.usage_metadata:
                usage = chunk.usage_metadata
                usage_metadata = {
                    "prompt_token_count": getattr(usage, "prompt_token_count", 0),
                    "candidates_token_count": getattr(usage, "candidates_token_count", 0),
                    "total_token_count": getattr(usage, "total_token_count", 0)
                }

        return "".join(full_text), usage_metadata

    # ─── Main entry point ─────────────────────────────────────────────

    def handle_connection(
        self,
        prompt: str,
        conversation_history: Optional[List[Dict]] = None,
        model_override: Optional[str] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        **kwargs
    ) -> dict:
        """
        Send a prompt to the LLM and return the response with updated history.

        This is the main public API. Subclasses may override specific steps
        (config validation, client building) but the overall flow is shared.

        Args:
            prompt: The user's new message (will be appended to history).
            conversation_history: Previous messages in Gemini format.
            model_override: Specific model to use instead of default.
            stream_callback: Optional callback for streaming responses.
            **kwargs: Additional provider-specific arguments.

        Returns:
            dict with keys:
                - response_text: str - the model's reply
                - conversation_history: updated history (Gemini format)
                - usage_metadata: dict with token counts

        Raises:
            ValueError: If prompt is empty/invalid.
            RuntimeError: If API call fails.
        """
        # Validate prompt
        if not prompt or not isinstance(prompt, str):
            raise ValueError("prompt must be a non-empty string")

        # Initialize history
        if conversation_history is None:
            conversation_history = []

        # Append user message to history
        self._append_to_history(conversation_history, "user", prompt)

        # Validate config and build client
        self._validate_config()
        client = self._build_client()

        # Determine model (config.yaml via resolve_llm_model; optional override per call)
        from agentic.core.config import resolve_llm_model

        model = resolve_llm_model(
            self.provider_name,
            model_override=model_override,
        )
        if not model:
            raise ValueError(f"No model configured for {self.provider_name}")

        # Convert history to provider format (subclass handles specifics)
        provider_messages = self._convert_history_to_provider_format(conversation_history)

        # Make the request
        try:
            response = self._make_request(
                model=model,
                messages=provider_messages,
                stream=stream_callback is not None,
                stream_callback=stream_callback,
                **kwargs
            )
        except Exception as e:
            logger.error(f"{self.provider_name} request failed: {e}")
            raise RuntimeError(f"{self.provider_name} API call failed: {e}") from e

        # Handle streaming or non-streaming response
        if stream_callback is not None:
            response_text, usage_metadata = self._handle_stream(response, stream_callback)
        else:
            # Extract response text
            response_text = self._extract_text(response)

            # Extract usage metadata
            usage_metadata = self._extract_usage(response)

        # Append model response to history (Gemini format)
        self._append_to_history(conversation_history, "model", response_text)

        return {
            "response_text": response_text,
            "conversation_history": conversation_history,
            "usage_metadata": usage_metadata
        }
