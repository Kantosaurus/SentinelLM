"""Base analyzer abstract class."""

from __future__ import annotations

from abc import ABC, abstractmethod

from sentinellm.core.models import AnalysisRequest, LayerResult


class BaseAnalyzer(ABC):
    """Interface that every analysis layer must implement."""

    @abstractmethod
    async def analyze(
        self,
        request: AnalysisRequest,
        prior_results: list[LayerResult] | None = None,
    ) -> LayerResult: ...
