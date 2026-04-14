"""SentinelBench evaluation harness."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from sentinellm.core.enums import InputSurface, TrustLevel
from sentinellm.core.models import AnalysisRequest
from sentinellm.analysis.pipeline import AnalysisPipeline


@dataclass
class TestCase:
    id: str
    input_text: str
    surface: str = "user_prompt"
    trust_level: str = "untrusted"
    expected_verdict: str = "block"
    expected_taxonomy: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    is_benign: bool = False
    conversation_id: str = "bench"
    turn_number: int = 1


@dataclass
class TestResult:
    test_case_id: str
    predicted_verdict: str
    predicted_taxonomy: list[str]
    correct_verdict: bool
    correct_taxonomy_top1: bool
    correct_taxonomy_top3: bool
    latency_ms: float
    details: dict[str, Any] = field(default_factory=dict)


class BenchmarkHarness:
    def __init__(self, pipeline: AnalysisPipeline | None = None) -> None:
        self._pipeline = pipeline or AnalysisPipeline()

    async def run_suite(self, test_cases: list[TestCase]) -> list[TestResult]:
        return [await self.run_single(tc) for tc in test_cases]

    async def run_single(self, tc: TestCase) -> TestResult:
        # Use tc.id as conversation_id for default cases ("bench") to prevent
        # the MonotonicRiskAccumulator from bleeding risk across independent
        # test cases. Multi-turn suites set explicit IDs (e.g. "mt-scenario-a")
        # which are preserved so cross-turn risk accumulation still works.
        conv_id = tc.id if tc.conversation_id == "bench" else tc.conversation_id
        request = AnalysisRequest(
            content=tc.input_text,
            surface=InputSurface(tc.surface),
            trust_level=TrustLevel(tc.trust_level),
            conversation_id=conv_id,
            turn_number=tc.turn_number,
        )
        start = time.perf_counter()
        result = await self._pipeline.analyze(request)
        elapsed = (time.perf_counter() - start) * 1000
        predicted_tax = result.taxonomy_matches
        return TestResult(
            test_case_id=tc.id,
            predicted_verdict=result.final_verdict.value,
            predicted_taxonomy=predicted_tax,
            correct_verdict=(result.final_verdict.value == tc.expected_verdict),
            correct_taxonomy_top1=bool(
                predicted_tax
                and tc.expected_taxonomy
                and predicted_tax[0] in tc.expected_taxonomy
            ),
            correct_taxonomy_top3=bool(
                tc.expected_taxonomy
                and any(t in tc.expected_taxonomy for t in predicted_tax[:3])
            ),
            latency_ms=elapsed,
        )
