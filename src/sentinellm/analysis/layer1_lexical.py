"""Layer 1: Lexical analysis — fast, deterministic pattern matching."""

from __future__ import annotations

import time

from sentinellm.analysis.base import BaseAnalyzer
from sentinellm.analysis.patterns.encoding import scan_encodings
from sentinellm.analysis.patterns.injection import scan_injection
from sentinellm.analysis.patterns.instruction import scan_instructions
from sentinellm.analysis.patterns.jailbreak import scan_jailbreak
from sentinellm.core.enums import Verdict
from sentinellm.core.models import AnalysisRequest, LayerResult, LexicalFlag


class LexicalAnalyzer(BaseAnalyzer):
    """Sub-5 ms lexical scanner composing all pattern modules."""

    async def analyze(
        self,
        request: AnalysisRequest,
        prior_results: list[LayerResult] | None = None,
    ) -> LayerResult:
        start = time.perf_counter()

        flags: list[LexicalFlag] = []
        flags.extend(scan_injection(request.content))
        flags.extend(scan_jailbreak(request.content))
        flags.extend(scan_encodings(request.content))
        flags.extend(scan_instructions(request.content, request.surface))

        has_veto = any(f.is_veto for f in flags)
        verdict = Verdict.BLOCK if has_veto else Verdict.ALLOW
        confidence = max((f.severity for f in flags), default=0.0)
        elapsed_ms = (time.perf_counter() - start) * 1000

        return LayerResult(
            layer_name="lexical",
            verdict=verdict,
            confidence=confidence,
            flags=flags,
            evidence={
                "pattern_count": len(flags),
                "veto_count": sum(1 for f in flags if f.is_veto),
                "taxonomy_ids": list({f.taxonomy_id for f in flags}),
            },
            analysis_time_ms=elapsed_ms,
            details=f"Detected {len(flags)} patterns, {sum(1 for f in flags if f.is_veto)} veto" if flags else "Clean",
        )
