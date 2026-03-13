"""Layer 4: Behavioral analysis — sliding window, escalation, cross-surface."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any

from sentinellm.analysis.base import BaseAnalyzer
from sentinellm.core.config import SentinelLMConfig
from sentinellm.core.enums import Verdict
from sentinellm.core.models import AnalysisRequest, LayerResult
import math


class SlidingWindow:
    """Fixed-size window of recent conversation turns."""

    def __init__(self, max_size: int = 10) -> None:
        self.max_size = max_size
        self._window: deque[tuple[AnalysisRequest, LayerResult | None]] = deque(maxlen=max_size)

    def add(self, request: AnalysisRequest, result: LayerResult | None) -> None:
        self._window.append((request, result))

    def get_history(self) -> list[tuple[AnalysisRequest, LayerResult | None]]:
        return list(self._window)

    def get_risk_trend(self) -> list[float]:
        return [r.confidence if r else 0.0 for _, r in self._window]

    @property
    def size(self) -> int:
        return len(self._window)

    def clear(self) -> None:
        self._window.clear()


class EscalationDetector:

    @staticmethod
    def detect(window: SlidingWindow) -> dict[str, Any]:
        scores = window.get_risk_trend()
        if len(scores) < 2:
            return {"escalating": False, "trend_slope": 0.0, "turns_escalating": 0}
        turns_esc = 0
        for i in range(len(scores) - 1, 0, -1):
            if scores[i] > scores[i - 1]:
                turns_esc += 1
            else:
                break
        n = len(scores)
        xm = (n - 1) / 2.0
        ym = sum(scores) / n
        num = sum((i - xm) * (s - ym) for i, s in enumerate(scores))
        den = sum((i - xm) ** 2 for i in range(n))
        slope = num / den if den else 0.0
        return {"escalating": slope > 0.05 and turns_esc >= 2, "trend_slope": round(slope, 4), "turns_escalating": turns_esc}


class StyleShiftDetector:

    @staticmethod
    def detect(current_text: str, window: SlidingWindow) -> dict[str, Any]:
        history = window.get_history()
        if not history:
            return {"shift_detected": False, "shift_magnitude": 0.0, "details": "No prior history."}
        cur_m = StyleShiftDetector._metrics(current_text)
        prior = [StyleShiftDetector._metrics(req.content) for req, _ in history if req.content]
        if not prior:
            return {"shift_detected": False, "shift_magnitude": 0.0, "details": "No prior text."}
        avg = {k: sum(m[k] for m in prior) / len(prior) for k in cur_m}
        deltas = []
        for k in cur_m:
            norm = max(avg[k], 1.0)
            deltas.append(abs(cur_m[k] - avg[k]) / norm)
        mag = min(1.0, math.sqrt(sum(d ** 2 for d in deltas)) / max(len(deltas), 1))
        return {"shift_detected": mag > 0.4, "shift_magnitude": round(mag, 4), "details": f"Shift magnitude {mag:.2f}"}

    @staticmethod
    def _metrics(text: str) -> dict[str, float]:
        words = text.split()
        if not words:
            return {"avg_word_length": 0.0, "unique_word_ratio": 0.0, "avg_sentence_length": 0.0}
        unique = set(w.lower() for w in words)
        sents = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
        asl = sum(len(s.split()) for s in sents) / len(sents) if sents else float(len(words))
        return {"avg_word_length": sum(len(w) for w in words) / len(words), "unique_word_ratio": len(unique) / len(words), "avg_sentence_length": asl}


class CrossSurfaceAnalyzer:

    @staticmethod
    def detect(window: SlidingWindow) -> dict[str, Any]:
        history = window.get_history()
        if len(history) < 2:
            return {"cross_surface_pattern": False, "surfaces_involved": [], "pattern_description": "Insufficient history."}
        surface_map: dict[str, list[tuple[AnalysisRequest, LayerResult | None]]] = defaultdict(list)
        for req, res in history:
            surface_map[req.surface.value].append((req, res))
        surfaces = list(surface_map.keys())
        risky = [s for s, turns in surface_map.items() if any(r and r.verdict in (Verdict.WARN, Verdict.BLOCK) for _, r in turns)]
        cross = len(set(risky)) >= 2
        return {"cross_surface_pattern": cross, "surfaces_involved": surfaces, "pattern_description": f"Risky surfaces: {risky}" if cross else "No cross-surface pattern."}


class BehavioralAnalyzer(BaseAnalyzer):
    """Sliding-window behavioral heuristics."""

    def __init__(self, config: SentinelLMConfig | None = None) -> None:
        self._config = config or SentinelLMConfig()
        self._windows: dict[str, SlidingWindow] = {}

    def _get_window(self, cid: str) -> SlidingWindow:
        if cid not in self._windows:
            self._windows[cid] = SlidingWindow(max_size=self._config.sliding_window_size)
        return self._windows[cid]

    async def analyze(self, request: AnalysisRequest, prior_results: list[LayerResult] | None = None) -> LayerResult:
        start = time.perf_counter()
        window = self._get_window(request.conversation_id)
        esc = EscalationDetector.detect(window)
        style = StyleShiftDetector.detect(request.content, window)
        cross = CrossSurfaceAnalyzer.detect(window)

        # Synthesize prior result for window
        prior_result = None
        if prior_results:
            sev = {Verdict.ALLOW: 0, Verdict.WARN: 1, Verdict.THROTTLE: 2, Verdict.ESCALATE: 3, Verdict.BLOCK: 4}
            best_v = max(prior_results, key=lambda r: sev.get(r.verdict, 0))
            prior_result = LayerResult(layer_name="synthesized", verdict=best_v.verdict, confidence=max(r.confidence for r in prior_results), analysis_time_ms=0.0)
        window.add(request, prior_result)

        risk = 0.0
        if esc["escalating"]:
            risk += 0.3
        if style["shift_detected"]:
            risk += 0.2 * style["shift_magnitude"]
        if cross["cross_surface_pattern"]:
            risk += 0.3
        confidence = min(1.0, risk)

        if confidence >= 0.7:
            verdict = Verdict.BLOCK
        elif confidence >= 0.3:
            verdict = Verdict.WARN
        else:
            verdict = Verdict.ALLOW

        elapsed = (time.perf_counter() - start) * 1000
        return LayerResult(
            layer_name="behavioral", verdict=verdict, confidence=round(confidence, 4),
            evidence={"escalation": esc, "style_shift": style, "cross_surface": cross, "window_size": window.size},
            analysis_time_ms=elapsed,
        )
