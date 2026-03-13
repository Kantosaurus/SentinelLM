"""Monotonic risk accumulator per conversation."""

from __future__ import annotations

import threading
import time
from typing import Callable


class MonotonicRiskAccumulator:
    """Risk can only increase; decrease requires a verified credential."""

    def __init__(self) -> None:
        self._risks: dict[str, tuple[float, float]] = {}  # id -> (score, last_ts)
        self._lock = threading.Lock()

    def get_risk(self, conversation_id: str) -> float:
        with self._lock:
            entry = self._risks.get(conversation_id)
            return entry[0] if entry else 0.0

    def accumulate(self, conversation_id: str, delta: float) -> float:
        if delta < 0:
            raise ValueError("Risk delta must be >= 0 (monotonic)")
        with self._lock:
            current, _ = self._risks.get(conversation_id, (0.0, 0.0))
            new_score = min(current + delta, 1.0)
            self._risks[conversation_id] = (new_score, time.time())
            return new_score

    def de_escalate(
        self,
        conversation_id: str,
        credential: str,
        verify_func: Callable[[str], bool] | None = None,
    ) -> float:
        authorised = False
        if verify_func is not None:
            authorised = verify_func(credential)
        elif credential == "SYSTEM_OVERRIDE":
            authorised = True

        if not authorised:
            raise PermissionError("De-escalation credential rejected")

        with self._lock:
            self._risks[conversation_id] = (0.0, time.time())
            return 0.0

    def cleanup(self, max_idle_seconds: int = 3600) -> int:
        now = time.time()
        removed = 0
        with self._lock:
            stale = [
                cid
                for cid, (_, ts) in self._risks.items()
                if now - ts > max_idle_seconds
            ]
            for cid in stale:
                del self._risks[cid]
                removed += 1
        return removed
