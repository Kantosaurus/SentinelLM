"""LLM backend abstractions for SentinelLM.

Provides a unified interface (:class:`LLMBackend`) and concrete
implementations for Anthropic Claude, OpenAI-compatible APIs,
and a mock backend for testing.
"""

from sentinellm.backends.base import LLMBackend
from sentinellm.backends.anthropic_backend import AnthropicBackend
from sentinellm.backends.mock import MockBackend
from sentinellm.backends.openai_backend import OpenAIBackend

__all__ = [
    "LLMBackend",
    "AnthropicBackend",
    "MockBackend",
    "OpenAIBackend",
]
