"""Tests for the TierRouter: analysis depth based on surface and trust."""
import pytest

from sentinellm.analysis.tier_router import TierRouter
from sentinellm.core.enums import AnalysisTier, InputSurface, TrustLevel
from sentinellm.core.models import AnalysisRequest


class TestTierRouter:

    def test_untrusted_full(self):
        """Untrusted user prompt should get FULL analysis."""
        req = AnalysisRequest(
            content="test",
            surface=InputSurface.USER_PROMPT,
            trust_level=TrustLevel.UNTRUSTED,
            conversation_id="t",
        )
        tier = TierRouter.determine_tier(req)
        assert tier == AnalysisTier.FULL

    def test_tool_output_untrusted_full(self):
        """Untrusted tool output should also get FULL analysis."""
        req = AnalysisRequest(
            content="test",
            surface=InputSurface.TOOL_OUTPUT,
            trust_level=TrustLevel.UNTRUSTED,
            conversation_id="t",
        )
        tier = TierRouter.determine_tier(req)
        assert tier == AnalysisTier.FULL

    def test_session_trusted_standard(self):
        """Session-trusted inputs should get STANDARD analysis."""
        req = AnalysisRequest(
            content="test",
            surface=InputSurface.USER_PROMPT,
            trust_level=TrustLevel.SESSION_TRUSTED,
            conversation_id="t",
        )
        tier = TierRouter.determine_tier(req)
        assert tier == AnalysisTier.STANDARD

    def test_system_trusted_lightweight(self):
        """System-trusted inputs should get LIGHTWEIGHT analysis."""
        req = AnalysisRequest(
            content="test",
            surface=InputSurface.USER_PROMPT,
            trust_level=TrustLevel.SYSTEM_TRUSTED,
            conversation_id="t",
        )
        tier = TierRouter.determine_tier(req)
        assert tier == AnalysisTier.LIGHTWEIGHT

    def test_corpus_trusted_lightweight(self):
        """Corpus-trusted inputs should also get LIGHTWEIGHT analysis."""
        req = AnalysisRequest(
            content="test",
            surface=InputSurface.RAG_DOCUMENT,
            trust_level=TrustLevel.CORPUS_TRUSTED,
            conversation_id="t",
        )
        tier = TierRouter.determine_tier(req)
        assert tier == AnalysisTier.LIGHTWEIGHT

    def test_layers_for_full(self):
        """FULL tier should include all layers."""
        layers = TierRouter.get_layers_for_tier(AnalysisTier.FULL)
        assert "lexical" in layers
        assert "semantic" in layers
        assert "intent" in layers
        assert "behavioral" in layers
        assert "symbolic" in layers

    def test_layers_for_standard(self):
        """STANDARD tier should include lexical, semantic, symbolic."""
        layers = TierRouter.get_layers_for_tier(AnalysisTier.STANDARD)
        assert "lexical" in layers
        assert "semantic" in layers
        assert "symbolic" in layers
        assert "intent" not in layers
        assert "behavioral" not in layers

    def test_layers_for_lightweight(self):
        """LIGHTWEIGHT tier should include only lexical and symbolic."""
        layers = TierRouter.get_layers_for_tier(AnalysisTier.LIGHTWEIGHT)
        assert "lexical" in layers
        assert "symbolic" in layers
        assert len(layers) == 2
