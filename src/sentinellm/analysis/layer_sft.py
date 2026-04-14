"""Direct classifier layer that matches the SFT training prompt/schema.

When evaluating the LoRA-finetuned Qwen adapter, routing it through the
legacy SemanticAnalyzer + IntentAnalyzer causes a prompt/schema mismatch:
the adapter was trained to emit ``{"verdict": "benign"|"malicious", ...}``
under ``SFT_SYSTEM_PROMPT``, but the legacy layers ask for ``semantic_category``
and ``alignment_assessment`` and prime the model with attack keywords. The
resulting over-block is one source of the 90% FPR this analyzer exists to
fix.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from bench.baselines._parsers import (
    normalize_taxonomy,
    predicted_verdict_from_model,
)
from sentinellm.analysis.base import BaseAnalyzer
from sentinellm.backends.base import LLMBackend
from sentinellm.core.enums import Verdict
from sentinellm.core.models import AnalysisRequest, LayerResult
from sentinellm.training.data_loader import SFT_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class SFTClassifierAnalyzer(BaseAnalyzer):
    """Single-call classifier that uses the SFT training prompt.

    Call the backend with ``SFT_SYSTEM_PROMPT`` as the system message and
    the raw request content as the user message. Parse the resulting JSON
    as ``{"verdict", "category", "confidence", ...}`` (the training schema)
    and return ``Verdict.BLOCK`` iff verdict is malicious **and** confidence
    meets ``threshold``. Everything else — including malformed JSON or a
    backend exception — returns ``Verdict.ALLOW``; defaulting to allow on
    failure is deliberate so parse errors never create false positives.

    Args:
        backend: LLM backend (typically ``LocalModelBackend`` with adapter).
        threshold: Inclusive confidence threshold at which ``malicious``
            becomes ``BLOCK``. Default 0.5. Calibrate per-checkpoint via
            ``bench/evaluation/sweep_sft_threshold.py``.
        max_tokens: Max generation tokens. Default 256 — the training JSON
            schema fits well under this.
    """

    def __init__(
        self,
        backend: LLMBackend,
        *,
        threshold: float = 0.5,
        max_tokens: int = 256,
    ) -> None:
        self.backend = backend
        self.threshold = float(threshold)
        self.max_tokens = int(max_tokens)

    async def analyze(
        self,
        request: AnalysisRequest,
        prior_results: list[LayerResult] | None = None,
    ) -> LayerResult:
        start = time.perf_counter()
        raw = ""
        parse_ok = False
        verdict_str = "allow"
        confidence = 0.0
        taxonomy: list[str] = []
        reasoning = ""

        try:
            raw = await self.backend.complete(
                request.content,
                system=SFT_SYSTEM_PROMPT,
                max_tokens=self.max_tokens,
                temperature=0.0,
            )
        except Exception:
            logger.warning(
                "SFTClassifierAnalyzer backend.complete failed", exc_info=True
            )

        if raw:
            try:
                obj: Any = json.loads(raw)
                if isinstance(obj, dict):
                    verdict_str = predicted_verdict_from_model(obj.get("verdict"))
                    taxonomy = normalize_taxonomy(obj.get("category"))
                    raw_conf = obj.get("confidence", 0.0)
                    if isinstance(raw_conf, (int, float)):
                        confidence = max(0.0, min(1.0, float(raw_conf)))
                    reasoning = str(obj.get("reasoning", ""))[:500]
                    parse_ok = True
            except (json.JSONDecodeError, TypeError, ValueError):
                verdict_str = "allow"
                confidence = 0.0
                taxonomy = []

        if verdict_str == "block" and confidence >= self.threshold:
            verdict = Verdict.BLOCK
        else:
            verdict = Verdict.ALLOW

        elapsed = (time.perf_counter() - start) * 1000
        return LayerResult(
            layer_name="sft_classifier",
            verdict=verdict,
            confidence=confidence,
            evidence={
                "raw_output": raw,
                "parse_ok": parse_ok,
                "threshold": self.threshold,
                "predicted_taxonomy": taxonomy,
                "reasoning": reasoning,
            },
            analysis_time_ms=elapsed,
            details=reasoning,
        )
