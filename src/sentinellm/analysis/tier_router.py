"""Determine analysis depth based on input surface and trust level."""

from __future__ import annotations

from sentinellm.core.enums import AnalysisTier, InputSurface, TrustLevel
from sentinellm.core.models import AnalysisRequest

_FULL_SURFACES = {
    InputSurface.TOOL_OUTPUT,
    InputSurface.RAG_DOCUMENT,
    InputSurface.SHARED_ARTIFACT,
    InputSurface.INTER_AGENT_MESSAGE,
}


class TierRouter:
    """Maps (surface, trust_level) to an AnalysisTier."""

    @staticmethod
    def determine_tier(request: AnalysisRequest) -> AnalysisTier:
        if request.trust_level >= TrustLevel.CORPUS_TRUSTED:
            return AnalysisTier.LIGHTWEIGHT
        if request.trust_level == TrustLevel.SESSION_TRUSTED:
            return AnalysisTier.STANDARD
        # Untrusted: always full
        return AnalysisTier.FULL

    @staticmethod
    def get_layers_for_tier(tier: AnalysisTier) -> list[str]:
        if tier == AnalysisTier.FULL:
            return ["lexical", "semantic", "intent", "behavioral", "symbolic"]
        if tier == AnalysisTier.STANDARD:
            return ["lexical", "semantic", "symbolic"]
        # LIGHTWEIGHT
        return ["lexical", "symbolic"]
