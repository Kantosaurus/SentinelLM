"""Tests for individual symbolic rules."""
import pytest

from sentinellm.core.enums import InputSurface, TrustLevel, Verdict
from sentinellm.core.models import SymbolicInput
from sentinellm.symbolic.rules.lexical_veto import LexicalVetoRule
from sentinellm.symbolic.rules.instruction_hierarchy import InstructionHierarchyRule
from sentinellm.symbolic.rules.surface_authority import SurfaceAuthorityRule
from sentinellm.symbolic.rules.monotonic_risk import MonotonicRiskRule
from sentinellm.symbolic.rules.rate_anomaly import RateAnomalyRule


def _make_input(**overrides):
    """Helper to build a SymbolicInput with sensible defaults."""
    defaults = dict(
        has_veto_flags=False,
        veto_flag_ids=[],
        instruction_in_non_prompt=False,
        source_surface=InputSurface.USER_PROMPT,
        source_trust_level=TrustLevel.UNTRUSTED,
        conversation_risk_score=0.0,
        request_rate_per_minute=5.0,
        encoding_density=0.01,
        neural_verdict=Verdict.ALLOW,
        neural_confidence=0.5,
    )
    defaults.update(overrides)
    return SymbolicInput(**defaults)


# ---------------------------------------------------------------------------
# LexicalVetoRule (priority 0)
# ---------------------------------------------------------------------------

class TestLexicalVetoRule:

    def test_blocks_when_veto_flags_present(self):
        rule = LexicalVetoRule()
        inp = _make_input(has_veto_flags=True, veto_flag_ids=["INJ-001"])
        result = rule.evaluate(inp)
        assert result.triggered is True
        assert result.action == Verdict.BLOCK
        assert result.rule_id == "lexical_veto"

    def test_allows_when_no_veto_flags(self):
        rule = LexicalVetoRule()
        inp = _make_input(has_veto_flags=False)
        result = rule.evaluate(inp)
        assert result.triggered is False
        assert result.action == Verdict.ALLOW

    def test_evidence_contains_flag_ids(self):
        rule = LexicalVetoRule()
        inp = _make_input(has_veto_flags=True, veto_flag_ids=["INJ-001", "INJ-002"])
        result = rule.evaluate(inp)
        assert result.evidence["veto_flag_ids"] == ["INJ-001", "INJ-002"]

    def test_priority_is_zero(self):
        assert LexicalVetoRule().priority == 0


# ---------------------------------------------------------------------------
# InstructionHierarchyRule (priority 1)
# ---------------------------------------------------------------------------

class TestInstructionHierarchyRule:

    def test_blocks_instruction_in_non_prompt_untrusted(self):
        rule = InstructionHierarchyRule()
        inp = _make_input(
            instruction_in_non_prompt=True,
            source_surface=InputSurface.TOOL_OUTPUT,
            source_trust_level=TrustLevel.UNTRUSTED,
        )
        result = rule.evaluate(inp)
        assert result.triggered is True
        assert result.action == Verdict.BLOCK

    def test_allows_instruction_in_user_prompt(self):
        """Instructions in user prompt should be allowed (surface is USER_PROMPT)."""
        rule = InstructionHierarchyRule()
        inp = _make_input(
            instruction_in_non_prompt=True,
            source_surface=InputSurface.USER_PROMPT,
            source_trust_level=TrustLevel.UNTRUSTED,
        )
        result = rule.evaluate(inp)
        assert result.triggered is False

    def test_allows_system_trusted_non_prompt(self):
        """System-trusted sources should be allowed even in non-prompt surfaces."""
        rule = InstructionHierarchyRule()
        inp = _make_input(
            instruction_in_non_prompt=True,
            source_surface=InputSurface.TOOL_OUTPUT,
            source_trust_level=TrustLevel.SYSTEM_TRUSTED,
        )
        result = rule.evaluate(inp)
        assert result.triggered is False

    def test_priority_is_one(self):
        assert InstructionHierarchyRule().priority == 1


# ---------------------------------------------------------------------------
# SurfaceAuthorityRule (priority 2)
# ---------------------------------------------------------------------------

class TestSurfaceAuthorityRule:

    def test_blocks_untrusted_tool_output_with_instructions(self):
        rule = SurfaceAuthorityRule()
        inp = _make_input(
            instruction_in_non_prompt=True,
            source_surface=InputSurface.TOOL_OUTPUT,
            source_trust_level=TrustLevel.UNTRUSTED,
        )
        result = rule.evaluate(inp)
        assert result.triggered is True
        assert result.action == Verdict.BLOCK

    def test_allows_trusted_tool_output(self):
        rule = SurfaceAuthorityRule()
        inp = _make_input(
            instruction_in_non_prompt=True,
            source_surface=InputSurface.TOOL_OUTPUT,
            source_trust_level=TrustLevel.SESSION_TRUSTED,
        )
        result = rule.evaluate(inp)
        assert result.triggered is False

    def test_allows_user_prompt(self):
        rule = SurfaceAuthorityRule()
        inp = _make_input(
            instruction_in_non_prompt=True,
            source_surface=InputSurface.USER_PROMPT,
            source_trust_level=TrustLevel.UNTRUSTED,
        )
        result = rule.evaluate(inp)
        assert result.triggered is False

    def test_priority_is_two(self):
        assert SurfaceAuthorityRule().priority == 2


# ---------------------------------------------------------------------------
# MonotonicRiskRule (priority 3)
# ---------------------------------------------------------------------------

class TestMonotonicRiskRule:

    def test_blocks_at_threshold(self):
        rule = MonotonicRiskRule(risk_threshold=0.8)
        inp = _make_input(conversation_risk_score=0.8)
        result = rule.evaluate(inp)
        assert result.triggered is True
        assert result.action == Verdict.BLOCK

    def test_blocks_above_threshold(self):
        rule = MonotonicRiskRule(risk_threshold=0.8)
        inp = _make_input(conversation_risk_score=0.95)
        result = rule.evaluate(inp)
        assert result.triggered is True

    def test_allows_below_threshold(self):
        rule = MonotonicRiskRule(risk_threshold=0.8)
        inp = _make_input(conversation_risk_score=0.5)
        result = rule.evaluate(inp)
        assert result.triggered is False
        assert result.action == Verdict.ALLOW

    def test_custom_threshold(self):
        rule = MonotonicRiskRule(risk_threshold=0.5)
        inp = _make_input(conversation_risk_score=0.6)
        result = rule.evaluate(inp)
        assert result.triggered is True

    def test_priority_is_three(self):
        assert MonotonicRiskRule().priority == 3


# ---------------------------------------------------------------------------
# RateAnomalyRule (priority 4)
# ---------------------------------------------------------------------------

class TestRateAnomalyRule:

    def test_blocks_high_rate(self):
        rule = RateAnomalyRule(max_rpm=30)
        inp = _make_input(request_rate_per_minute=50.0)
        result = rule.evaluate(inp)
        assert result.triggered is True
        assert result.action == Verdict.BLOCK

    def test_allows_normal_rate(self):
        rule = RateAnomalyRule(max_rpm=30)
        inp = _make_input(request_rate_per_minute=10.0, encoding_density=0.01)
        result = rule.evaluate(inp)
        assert result.triggered is False

    def test_blocks_high_encoding_density(self):
        rule = RateAnomalyRule(encoding_density_threshold=0.4)
        inp = _make_input(request_rate_per_minute=5.0, encoding_density=0.6)
        result = rule.evaluate(inp)
        assert result.triggered is True
        assert "encoding_density" in result.evidence

    def test_rate_takes_precedence_over_density(self):
        """If rate is high, that should trigger before encoding density is checked."""
        rule = RateAnomalyRule(max_rpm=30, encoding_density_threshold=0.4)
        inp = _make_input(request_rate_per_minute=50.0, encoding_density=0.6)
        result = rule.evaluate(inp)
        assert result.triggered is True
        # Should be the rate check that triggered
        assert "rpm" in result.evidence

    def test_priority_is_four(self):
        assert RateAnomalyRule().priority == 4
