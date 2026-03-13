"""OpenAI-compatible backend for SentinelLM.

Supports OpenAI's API as well as any OpenAI-compatible endpoint
(e.g., Azure OpenAI, local vLLM, Ollama with OpenAI compatibility).
"""

from __future__ import annotations

import logging
import os
from typing import Any

from sentinellm.backends.base import LLMBackend
from sentinellm.core.exceptions import AnalysisError

logger = logging.getLogger(__name__)


class OpenAIBackend(LLMBackend):
    """LLM backend using the OpenAI API (or any compatible endpoint).

    Args:
        api_key: OpenAI API key. If ``None``, reads from the
            ``OPENAI_API_KEY`` environment variable.
        model: Model identifier to use for chat completions.
        base_url: Custom API base URL for OpenAI-compatible services.
            If ``None``, uses the default OpenAI endpoint.
        embedding_model: Model to use for embeddings.

    Raises:
        AnalysisError: If the ``openai`` package is not installed or
            if no API key is available.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o",
        base_url: str | None = None,
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        try:
            import openai  # noqa: F811
        except ImportError as exc:
            raise AnalysisError(
                "The 'openai' package is required for OpenAIBackend. "
                "Install it with: pip install openai"
            ) from exc

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise AnalysisError(
                "OpenAI API key must be provided via the 'api_key' parameter "
                "or the OPENAI_API_KEY environment variable."
            )

        self.model = model
        self.embedding_model = embedding_model

        client_kwargs: dict[str, Any] = {"api_key": resolved_key}
        if base_url is not None:
            client_kwargs["base_url"] = base_url

        self.client = openai.AsyncOpenAI(**client_kwargs)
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
        """Send a chat completion request to the OpenAI-compatible API.

        Constructs a messages list with an optional system message and the
        user prompt, then extracts the assistant's reply.
        """
        if self._closed:
            raise AnalysisError("OpenAIBackend has been closed.")

        messages: list[dict[str, str]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        if response_format is not None:
            kwargs["response_format"] = response_format

        try:
            response = await self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise AnalysisError(f"OpenAI API request failed: {exc}") from exc

        choice = response.choices[0] if response.choices else None
        if choice is None or choice.message is None or choice.message.content is None:
            raise AnalysisError(
                "OpenAI response contained no message content."
            )

        return choice.message.content

    async def embed(self, text: str) -> list[float]:
        """Get an embedding vector for *text* using the OpenAI embeddings API."""
        if self._closed:
            raise AnalysisError("OpenAIBackend has been closed.")

        try:
            response = await self.client.embeddings.create(
                model=self.embedding_model,
                input=text,
            )
        except Exception as exc:
            raise AnalysisError(f"OpenAI embedding request failed: {exc}") from exc

        if not response.data:
            raise AnalysisError("OpenAI embedding response contained no data.")

        return response.data[0].embedding

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Get embedding vectors for multiple texts in a single API call.

        Uses the OpenAI batch embedding API which accepts a list of inputs.
        """
        if self._closed:
            raise AnalysisError("OpenAIBackend has been closed.")

        if not texts:
            return []

        try:
            response = await self.client.embeddings.create(
                model=self.embedding_model,
                input=texts,
            )
        except Exception as exc:
            raise AnalysisError(
                f"OpenAI batch embedding request failed: {exc}"
            ) from exc

        if not response.data:
            raise AnalysisError(
                "OpenAI batch embedding response contained no data."
            )

        # Sort by index to ensure ordering matches input.
        sorted_data = sorted(response.data, key=lambda d: d.index)
        return [item.embedding for item in sorted_data]

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if not self._closed:
            self._closed = True
            try:
                await self.client.close()
            except Exception:
                logger.debug("Error closing OpenAI client", exc_info=True)
