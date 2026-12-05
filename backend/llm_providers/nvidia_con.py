"""
NVIDIA NIM API connector.

Connects to NVIDIA's OpenAI-compatible chat completions API at integrate.api.nvidia.com.
Free models and API keys: https://build.nvidia.com/models

Each hosted model family can use a different invocation profile (payload shape,
defaults, streaming options). Register new profiles in ``NVIDIA_INVOCATION_PROFILES``
or map exact model ids in ``NVIDIA_MODEL_PROFILE_OVERRIDES``.

Supported profiles today:
  - nemotron_thinking: nvidia/nemotron-* (enable_thinking + reasoning_budget)
  - minimax_nim: minimaxai/minimax-* (plain chat payload; multimodal-capable)
  - openai_compat: fallback for other NIM models (plain payload)

Environment Variables:
    NVIDIA_API_KEY: Required API key (nvapi-...) from NVIDIA Build
    NVIDIA_BASE_URL: Optional. Defaults to https://integrate.api.nvidia.com/v1
    NVIDIA_ENABLE_THINKING: Optional. Nemotron profile only. Default true
    NVIDIA_REASONING_BUDGET: Optional. Nemotron profile only. Default 16384
    NVIDIA_TEMPERATURE: Optional. Overrides profile default when set
    NVIDIA_TOP_P: Optional. Overrides profile default when set

Model id: backend/config.yaml ``llm_routing``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from .base import BaseLLMProvider
from .streaming import combine_openai_message_text, iter_openai_chat_delta_text

logger = logging.getLogger(__name__)

NVIDIA_BASE_URL: str = os.getenv(
    "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
)
DEFAULT_REASONING_BUDGET = 16384


def _env_bool(name: str, default: bool) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def build_nemotron_extra_body() -> Dict[str, Any]:
    enable_thinking = _env_bool("NVIDIA_ENABLE_THINKING", True)
    reasoning_budget = _env_int("NVIDIA_REASONING_BUDGET", DEFAULT_REASONING_BUDGET)
    return {
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "reasoning_budget": reasoning_budget,
    }


@dataclass(frozen=True)
class NvidiaInvocationProfile:
    """Per-model-family request builder for NVIDIA NIM chat/completions."""

    name: str
    model_substrings: Tuple[str, ...] = ()
    default_max_tokens: int = 8192
    default_temperature: float = 1.0
    default_top_p: float = 0.95
    extra_body_factory: Optional[Callable[[], Dict[str, Any]]] = None
    stream_include_usage: bool = False


# Order matters: first matching profile wins (most specific profiles first).
NVIDIA_INVOCATION_PROFILES: Tuple[NvidiaInvocationProfile, ...] = (
    NvidiaInvocationProfile(
        name="nemotron_thinking",
        model_substrings=("nemotron",),
        default_max_tokens=16384,
        default_temperature=1.0,
        default_top_p=0.95,
        extra_body_factory=build_nemotron_extra_body,
        stream_include_usage=True,
    ),
    NvidiaInvocationProfile(
        name="minimax_nim",
        model_substrings=("minimax",),
        default_max_tokens=8192,
        default_temperature=1.0,
        default_top_p=0.95,
        # Plain payload per NVIDIA MiniMax-M3 docs; supports multimodal content lists.
    ),
)

NVIDIA_OPENAI_COMPAT_PROFILE = NvidiaInvocationProfile(
    name="openai_compat",
    default_max_tokens=8192,
    default_temperature=1.0,
    default_top_p=0.95,
)

# Exact model id → profile name (highest precedence; add new models here).
NVIDIA_MODEL_PROFILE_OVERRIDES: Dict[str, str] = {
    "nvidia/nemotron-3-ultra-550b-a55b": "nemotron_thinking",
    "minimaxai/minimax-m3": "minimax_nim",
}

_PROFILE_BY_NAME: Dict[str, NvidiaInvocationProfile] = {
    p.name: p for p in NVIDIA_INVOCATION_PROFILES
}
_PROFILE_BY_NAME[NVIDIA_OPENAI_COMPAT_PROFILE.name] = NVIDIA_OPENAI_COMPAT_PROFILE


def resolve_nvidia_profile(model: str) -> NvidiaInvocationProfile:
    """
    Resolve the invocation profile for a NVIDIA NIM model id.

    Precedence: exact id override → substring profile match → openai_compat fallback.
    """
    model_id = (model or "").strip()
    override_name = NVIDIA_MODEL_PROFILE_OVERRIDES.get(model_id)
    if override_name and override_name in _PROFILE_BY_NAME:
        return _PROFILE_BY_NAME[override_name]

    lowered = model_id.lower()
    for profile in NVIDIA_INVOCATION_PROFILES:
        if any(token in lowered for token in profile.model_substrings):
            return profile

    logger.debug(
        "nvidia_con: no specific profile for model '%s'; using openai_compat",
        model_id,
    )
    return NVIDIA_OPENAI_COMPAT_PROFILE


def is_nvidia_minimax_model(model: str) -> bool:
    return resolve_nvidia_profile(model).name == "minimax_nim"


def uses_nemotron_thinking(model: str) -> bool:
    return resolve_nvidia_profile(model).name == "nemotron_thinking"


def default_max_tokens_for_model(model: str) -> int:
    return resolve_nvidia_profile(model).default_max_tokens


def build_create_kwargs(
    *,
    model: str,
    messages: List[Dict],
    stream: bool,
    max_tokens: int,
    temperature: float,
    top_p: float,
    response_format: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build chat.completions kwargs using the model's NVIDIA invocation profile."""
    profile = resolve_nvidia_profile(model)
    create_kw: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        create_kw["response_format"] = response_format
    if profile.extra_body_factory is not None:
        create_kw["extra_body"] = profile.extra_body_factory()
    if stream:
        create_kw["stream"] = True
        if profile.stream_include_usage:
            create_kw["stream_options"] = {"include_usage": True}
    return create_kw


class NvidiaProvider(BaseLLMProvider):
    """NVIDIA NIM provider using OpenAI-compatible chat completions."""

    provider_name = "nvidia"
    api_key_env_var = "NVIDIA_API_KEY"
    default_model = "nvidia/nemotron-3-ultra-550b-a55b"

    def _validate_config(self) -> None:
        self._api_key = os.getenv("NVIDIA_API_KEY")
        if not self._api_key:
            logger.error("NVIDIA chosen but NVIDIA_API_KEY is not set.")
            raise RuntimeError("NVIDIA chosen but NVIDIA_API_KEY is not set.")

    def _convert_history_to_provider_format(self, history: List[Dict]) -> List[Dict]:
        return self._convert_history_to_openai_format(history)

    def _build_client(self):
        import openai

        if self._client is None:
            base_url = os.getenv("NVIDIA_BASE_URL", NVIDIA_BASE_URL)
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
        profile = resolve_nvidia_profile(model)

        kwargs.pop("response_json_schema", None)
        kwargs.pop("response_mime_type", None)
        kwargs.pop("reasoning_split", None)
        response_format = kwargs.pop("response_format", None)

        try:
            max_tokens = int(
                kwargs.pop("max_output_tokens", None) or profile.default_max_tokens
            )
        except (TypeError, ValueError):
            max_tokens = profile.default_max_tokens
        max_tokens = max(1, max_tokens)

        env_temperature = os.getenv("NVIDIA_TEMPERATURE")
        env_top_p = os.getenv("NVIDIA_TOP_P")
        temperature = (
            _env_float("NVIDIA_TEMPERATURE", profile.default_temperature)
            if env_temperature
            else profile.default_temperature
        )
        top_p = (
            _env_float("NVIDIA_TOP_P", profile.default_top_p)
            if env_top_p
            else profile.default_top_p
        )

        if kwargs:
            logger.warning(
                "nvidia_con: ignoring unsupported _make_request kwargs: %s",
                sorted(kwargs.keys()),
            )

        logger.debug(
            "nvidia_con: model=%s profile=%s stream=%s",
            model,
            profile.name,
            stream,
        )

        create_kw = build_create_kwargs(
            model=model,
            messages=messages,
            stream=stream,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            response_format=response_format,
        )
        return client.chat.completions.create(**create_kw)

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
            logger.error("Error processing NVIDIA stream: %s", e)
            if not full_text:
                raise RuntimeError(f"Failed to process NVIDIA response: {e}") from e
        return "".join(full_text), usage_metadata

    def _extract_text(self, response) -> str:
        try:
            message = response.choices[0].message
            return combine_openai_message_text(message)
        except (IndexError, AttributeError) as e:
            logger.error("Invalid response structure from NVIDIA: %s", e)
            raise RuntimeError("Invalid response from NVIDIA API") from e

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


_nvidia_provider = NvidiaProvider()


def handle_nvidia_connection(
    prompt: str = None,
    conversation_history: List[Dict] = None,
    model_override: Optional[str] = None,
    stream_callback: Optional[Callable[[str], None]] = None,
    **kwargs,
) -> dict:
    """Handle connection to NVIDIA NIM API."""
    return _nvidia_provider.handle_connection(
        prompt=prompt,
        conversation_history=conversation_history,
        model_override=model_override,
        stream_callback=stream_callback,
        **kwargs,
    )
