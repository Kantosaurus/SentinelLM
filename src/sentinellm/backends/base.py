"""Abstract base class for LLM backends.

All LLM providers must implement this interface to be usable
with SentinelLM's neural analysis layers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LLMBackend(ABC):
    """Abstract interface for LLM provider backends.

    Backends must support text completion and embedding generation.
    Implementations should handle authentication, rate limiting,
    and retries internally.
    """

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        system: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Send a completion request and return the text response.

        Args:
            prompt: The user prompt to send.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0.0 = deterministic).
            system: Optional system prompt.
            response_format: Optional response format specification
                (e.g., ``{"type": "json_object"}``).

        Returns:
            The generated text response.

        Raises:
            AnalysisError: If the backend request fails.
        """
        ...

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Get an embedding vector for the given text.

        Args:
            text: The text to embed.

        Returns:
            A list of floats representing the embedding vector.

        Raises:
            AnalysisError: If the embedding request fails.
        """
        ...

    @abstractmethod
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Get embedding vectors for multiple texts.

        Args:
            texts: The texts to embed.

        Returns:
            A list of embedding vectors, one per input text.

        Raises:
            AnalysisError: If the embedding request fails.
        """
        ...

    @abstractmethod
    async def close(self) -> None:
        """Clean up resources such as HTTP clients and connections.

        Should be called when the backend is no longer needed.
        """
        ...

    async def __aenter__(self) -> LLMBackend:
        """Support async context manager usage."""
        return self

    async def __aexit__(self, exc_type: type | None, exc_val: BaseException | None, exc_tb: Any) -> None:
        """Close resources on context manager exit."""
        await self.close()
