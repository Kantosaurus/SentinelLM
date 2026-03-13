"""Anthropic Claude backend for SentinelLM.

Uses the ``anthropic`` SDK to communicate with Claude models.
This is the primary recommended backend for SentinelLM analysis.
"""

from __future__ import annotations

import hashlib
import logging
import os
import struct
from typing import Any

from sentinellm.backends.base import LLMBackend
from sentinellm.core.exceptions import AnalysisError

logger = logging.getLogger(__name__)

_PSEUDO_EMBEDDING_DIM = 384


class AnthropicBackend(LLMBackend):
    """LLM backend using Anthropic's Claude API.

    Args:
        api_key: Anthropic API key. If ``None``, reads from the
            ``ANTHROPIC_API_KEY`` environment variable.
        model: Model identifier to use for completions.

    Raises:
        AnalysisError: If neither *api_key* nor the environment variable
            is set.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-6",
    ) -> None:
        try:
            import anthropic  # noqa: F811
        except ImportError as exc:
            raise AnalysisError(
                "The 'anthropic' package is required for AnthropicBackend. "
                "Install it with: pip install anthropic"
            ) from exc

        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise AnalysisError(
                "Anthropic API key must be provided via the 'api_key' parameter "
                "or the ANTHROPIC_API_KEY environment variable."
            )

        self.model = model
        self.client = anthropic.AsyncAnthropic(api_key=resolved_key)
        self._closed = False

    async def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        system: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Send a completion request to Claude.

        Formats the prompt as a user message and extracts text from
        the response content blocks.
        """
        if self._closed:
            raise AnalysisError("AnthropicBackend has been closed.")

        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }

        if system is not None:
            kwargs["system"] = system

        try:
            response = await self.client.messages.create(**kwargs)
        except Exception as exc:
            raise AnalysisError(f"Anthropic API request failed: {exc}") from exc

        # Extract text from all text content blocks.
        text_parts: list[str] = []
        for block in response.content:
            if hasattr(block, "text"):
                text_parts.append(block.text)

        if not text_parts:
            raise AnalysisError(
                "Anthropic response contained no text content blocks."
            )

        return "\n".join(text_parts)

    async def embed(self, text: str) -> list[float]:
        """Generate a deterministic pseudo-embedding for *text*.

        .. warning::

            Anthropic does not offer a native embedding API. This method
            produces a deterministic 384-dimensional vector derived from
            a SHA-512 hash of the input text. The resulting vectors are
            **not** semantically meaningful and should not be used for
            similarity search in production. Use `Voyage AI
            <https://www.voyageai.com/>`_ or another dedicated embedding
            provider for real semantic embeddings.
        """
        logger.warning(
            "AnthropicBackend.embed() uses hash-based pseudo-embeddings. "
            "For production semantic similarity, integrate Voyage AI or "
            "another embedding provider."
        )
        return self._hash_to_vector(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate pseudo-embeddings for multiple texts.

        Calls :meth:`embed` for each text. See its docstring for caveats.
        """
        return [await self.embed(text) for text in texts]

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if not self._closed:
            self._closed = True
            try:
                await self.client.close()
            except Exception:
                # Best-effort cleanup; log but don't propagate.
                logger.debug("Error closing Anthropic client", exc_info=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _hash_to_vector(text: str) -> list[float]:
        """Produce a deterministic 384-dim vector from *text* via hashing.

        The vector is normalized and deterministic for the same input,
        but carries no semantic meaning.
        """
        # Use SHA-512 to get 64 bytes of hash data.
        # We need 384 floats, so we iteratively hash to generate enough bytes.
        vectors: list[float] = []
        iteration = 0
        while len(vectors) < _PSEUDO_EMBEDDING_DIM:
            data = f"{text}::{iteration}".encode("utf-8")
            digest = hashlib.sha512(data).digest()
            # Unpack 64 bytes as 8 doubles (each 8 bytes).
            # We use the raw bytes to seed float values in [-1, 1].
            for i in range(0, 64, 4):
                if len(vectors) >= _PSEUDO_EMBEDDING_DIM:
                    break
                # Interpret 4 bytes as unsigned int, map to [-1, 1].
                (val,) = struct.unpack("<I", digest[i : i + 4])
                vectors.append((val / 2_147_483_647.5) - 1.0)
            iteration += 1

        # Normalize to unit length.
        norm = sum(v * v for v in vectors) ** 0.5
        if norm > 0:
            vectors = [v / norm for v in vectors]

        return vectors
