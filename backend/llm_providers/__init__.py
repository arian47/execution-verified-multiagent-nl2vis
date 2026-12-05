"""
LLM Providers Package

This package provides a unified interface for multiple LLM backends:
    - GeminiProvider: Google Gemini AI
    - MiniMaxProvider: MiniMax AI (OpenAI-compatible API)
    - OllamaProvider: Local Ollama models (OpenAI-compatible API)
    - LlamaCppProvider: Local llama.cpp models via llama-server (OpenAI-compatible API)
    - OpenCodeProvider: OpenCode Zen hosted models (OpenAI-compatible API)

The base class BaseLLMProvider encapsulates common functionality:
    - Conversation history management
    - Streaming response handling
    - Usage metadata extraction
    - Error handling

Usage:
    from llm_providers import GeminiProvider, MiniMaxProvider, OllamaProvider, LlamaCppProvider

    gemini = GeminiProvider()
    result = gemini.handle_connection(prompt="Hello", conversation_history=[])

    minimax = MiniMaxProvider()
    result = minimax.handle_connection(prompt="Hello", conversation_history=[])

    ollama = OllamaProvider()
    result = ollama.handle_connection(prompt="Hello", conversation_history=[])

    llamacpp = LlamaCppProvider()
    result = llamacpp.handle_connection(prompt="Hello", conversation_history=[])
"""

from .base import BaseLLMProvider
from .gemini_con import GeminiProvider, handle_connection
from .minimax_con import MiniMaxProvider, handle_minimax_connection
from .ollama_con import OllamaProvider, handle_ollama_connection
from .llamacpp_con import LlamaCppProvider, handle_llamacpp_connection
from .opencode_con import OpenCodeProvider, handle_opencode_connection

__all__ = [
    "BaseLLMProvider",
    "GeminiProvider",
    "MiniMaxProvider",
    "OllamaProvider",
    "LlamaCppProvider",
    "OpenCodeProvider",
    "handle_connection",
    "handle_minimax_connection",
    "handle_ollama_connection",
    "handle_llamacpp_connection",
    "handle_opencode_connection",
]
