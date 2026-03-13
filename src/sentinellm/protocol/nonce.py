"""Monotonic nonce generation and replay detection."""

from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone


class NonceGenerator:
    """Thread-safe, monotonically increasing nonce generator."""

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self._seq = 0
        self._lock = threading.Lock()

    def generate(self) -> str:
        with self._lock:
            date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
            nonce = f"n-{date_str}-{self._session_id}-{self._seq:06d}"
            self._seq += 1
            return nonce


class NonceValidator:
    """Sliding-window replay detector."""

    def __init__(self, window_size: int = 10000) -> None:
        self._window: deque[str] = deque(maxlen=window_size)
        self._seen: set[str] = set()
        self._window_size = window_size
        self._lock = threading.Lock()

    def validate(self, nonce: str) -> bool:
        """Return True if *nonce* has not been seen; reject replays."""
        with self._lock:
            if nonce in self._seen:
                return False
            if len(self._window) >= self._window_size:
                evicted = self._window[0]
                self._seen.discard(evicted)
            self._window.append(nonce)
            self._seen.add(nonce)
            return True

    @staticmethod
    def _parse_nonce(nonce: str) -> tuple[str, str, int]:
        parts = nonce.split("-")
        if len(parts) != 4 or parts[0] != "n":
            raise ValueError(f"Invalid nonce format: {nonce}")
        return parts[1], parts[2], int(parts[3])
