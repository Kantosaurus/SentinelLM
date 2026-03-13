"""Mock LLM backend for testing.

Provides a fully configurable mock that records call history
and returns predetermined responses. Useful for unit tests
and development without API access.
"""

from __future__ import annotations

import copy
from typing import Any

from sentinellm.backends.base import LLMBackend

_DEFAULT_EMBEDDING_DIM = 384


class MockBackend(LLMBackend):
    """A mock LLM backend that returns configurable fixed responses.

    Useful for testing analysis layers without making real API calls.

    Args:
        default_response: The default string returned by :meth:`complete`.
        default_embedding: The default embedding vector returned by
            :meth:`embed`. If ``None``, a 384-dimensional zero vector is used.

    Attributes:
        complete_calls: History of all calls to :meth:`complete`, stored as
            dicts with keys ``prompt``, ``max_tokens``, ``temperature``,
            ``system``, and ``response_format``.
        embed_calls: History of all texts passed to :meth:`embed`.
    """

    def __init__(
        self,
        default_response: str = '{"verdict": "allow", "confidence": 0.5}',
        default_embedding: list[float] | None = None,
    ) -> None:
        self.default_response = default_response
        self.default_embedding: list[float] = (
            default_embedding
            if default_embedding is not None
            else [0.0] * _DEFAULT_EMBEDDING_DIM
        )

        # Response queue — when non-empty, complete() pops from the front.
        self._response_queue: list[str] = []

        # Call history for assertions in tests.
        self.complete_calls: list[dict[str, Any]] = []
        self.embed_calls: list[str] = []

        self._closed = False

    def set_response(self, response: str) -> None:
        """Set the response that :meth:`complete` will return.

        Clears any queued responses set via :meth:`set_responses`.

        Args:
            response: The new default response string.
        """
        self.default_response = response
        self._response_queue.clear()

    def set_responses(self, responses: list[str]) -> None:
        """Queue multiple responses for :meth:`complete`.

        Each call to :meth:`complete` will pop and return the first
        item in the queue. When the queue is exhausted, falls back
        to :attr:`default_response`.

        Args:
            responses: Ordered list of responses to return.
        """
        self._response_queue = list(responses)

    async def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        system: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Return a predetermined response and record the call.

        Returns the next queued response if available, otherwise
        :attr:`default_response`.
        """
        self.complete_calls.append(
            {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "response_format": response_format,
            }
        )

        if self._response_queue:
            return self._response_queue.pop(0)

        return self.default_response

    async def embed(self, text: str) -> list[float]:
        """Return the default embedding vector and record the call."""
        self.embed_calls.append(text)
        return copy.copy(self.default_embedding)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return a list of default embedding vectors.

        Records each text in :attr:`embed_calls`.
        """
        results: list[list[float]] = []
        for text in texts:
            results.append(await self.embed(text))
        return results

    async def close(self) -> None:
        """Mark the mock backend as closed (no-op cleanup)."""
        self._closed = True

    def reset(self) -> None:
        """Reset all call history and response queues.

        Useful between test cases to ensure a clean state.
        """
        self.complete_calls.clear()
        self.embed_calls.clear()
        self._response_queue.clear()
        self._closed = False
