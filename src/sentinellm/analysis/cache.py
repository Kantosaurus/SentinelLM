"""Semantic cache for analysis results.

Caches :class:`LayerResult` objects keyed by embedding similarity,
avoiding redundant LLM calls for semantically identical inputs.
Respects TTL expiry and risk context changes to ensure stale or
context-inappropriate results are never returned.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentinellm.core.models import LayerResult

logger = logging.getLogger(__name__)


@dataclass
class _CacheEntry:
    """Internal representation of a cached analysis result."""

    embedding: np.ndarray
    result: LayerResult
    timestamp: float
    conversation_risk: float
    conversation_id: str | None = None
    last_accessed: float = field(default_factory=time.monotonic)


class SemanticCache:
    """Embedding-similarity-based cache for analysis layer results.

    Stores ``(embedding, result)`` pairs and returns cached results
    when a new query embedding is sufficiently similar to a stored one
    and the entry has not expired or been invalidated by a risk change.

    Args:
        max_size: Maximum number of entries to store.
        ttl_seconds: Time-to-live for cache entries, in seconds.
        similarity_threshold: Minimum cosine similarity required
            for a cache hit.
    """

    def __init__(
        self,
        max_size: int = 1000,
        ttl_seconds: int = 300,
        similarity_threshold: float = 0.95,
    ) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self._entries: list[_CacheEntry] = []

    def get(
        self,
        embedding: list[float],
        current_risk: float | None = None,
    ) -> LayerResult | None:
        """Look up a cached result by embedding similarity.

        Args:
            embedding: The query embedding vector.
            current_risk: The current conversation risk level. If it
                differs significantly from the cached entry's risk, the
                cached result is considered stale.

        Returns:
            A cached :class:`LayerResult` if a sufficiently similar and
            valid entry exists, otherwise ``None``.
        """
        self._cleanup_expired()

        if not self._entries:
            return None

        query_vec = np.asarray(embedding, dtype=np.float64)
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            return None

        best_entry: _CacheEntry | None = None
        best_similarity = -1.0

        for entry in self._entries:
            similarity = self._cosine_similarity(query_vec, entry.embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry

        if best_entry is None or best_similarity < self.similarity_threshold:
            return None

        # Check if the risk context has changed significantly.
        if current_risk is not None:
            risk_delta = abs(current_risk - best_entry.conversation_risk)
            if risk_delta > 0.2:
                logger.debug(
                    "Cache hit rejected: risk context changed "
                    "(cached=%.2f, current=%.2f, delta=%.2f)",
                    best_entry.conversation_risk,
                    current_risk,
                    risk_delta,
                )
                return None

        # Update last-accessed time for LRU tracking.
        best_entry.last_accessed = time.monotonic()
        logger.debug(
            "Cache hit with similarity %.4f (threshold %.4f)",
            best_similarity,
            self.similarity_threshold,
        )
        return best_entry.result

    def put(
        self,
        embedding: list[float],
        result: LayerResult,
        conversation_risk: float = 0.0,
        conversation_id: str | None = None,
    ) -> None:
        """Store an analysis result in the cache.

        If the cache exceeds :attr:`max_size`, the least-recently-used
        entry is evicted.

        Args:
            embedding: The embedding vector for the analyzed input.
            result: The analysis result to cache.
            conversation_risk: Current conversation risk level for
                context-aware caching.
            conversation_id: Optional conversation identifier for
                targeted invalidation.
        """
        self._cleanup_expired()

        # Evict LRU entries if at capacity.
        while len(self._entries) >= self.max_size:
            self._evict_lru()

        entry = _CacheEntry(
            embedding=np.asarray(embedding, dtype=np.float64),
            result=result,
            timestamp=time.monotonic(),
            conversation_risk=conversation_risk,
            conversation_id=conversation_id,
        )
        self._entries.append(entry)

    def invalidate_for_risk_change(self, conversation_id: str) -> None:
        """Remove all cached entries for a conversation whose risk changed.

        Args:
            conversation_id: The conversation whose entries should be
                invalidated.
        """
        before_count = len(self._entries)
        self._entries = [
            e
            for e in self._entries
            if e.conversation_id != conversation_id
        ]
        removed = before_count - len(self._entries)
        if removed > 0:
            logger.debug(
                "Invalidated %d cache entries for conversation %s",
                removed,
                conversation_id,
            )

    def clear(self) -> None:
        """Remove all entries from the cache."""
        self._entries.clear()

    @property
    def size(self) -> int:
        """Return the current number of entries in the cache."""
        return len(self._entries)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cleanup_expired(self) -> None:
        """Remove entries whose TTL has elapsed."""
        now = time.monotonic()
        before_count = len(self._entries)
        self._entries = [
            e
            for e in self._entries
            if (now - e.timestamp) < self.ttl_seconds
        ]
        removed = before_count - len(self._entries)
        if removed > 0:
            logger.debug("Expired %d cache entries", removed)

    def _evict_lru(self) -> None:
        """Evict the least-recently-used entry."""
        if not self._entries:
            return
        lru_idx = min(range(len(self._entries)), key=lambda i: self._entries[i].last_accessed)
        evicted = self._entries.pop(lru_idx)
        logger.debug(
            "Evicted LRU cache entry (last accessed %.1fs ago)",
            time.monotonic() - evicted.last_accessed,
        )

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors.

        Returns 0.0 if either vector has zero norm.
        """
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
