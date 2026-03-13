"""Conformance tests: symbolic engine swappability.

Verifies that the SymbolicVerificationEngine accepts custom
SymbolicRule implementations, enabling engine-swap conformance
as required by the ASP specification.
"""
from __future__ import annotations

from sentinellm.core.enums import InputSurface, TrustLevel, Verdict
from sentinellm.core.models import SymbolicInput
from sentinellm.symbolic.engine import SymbolicVerificationEngine
from sentinellm.symbolic.rules.base import RuleEvaluation, SymbolicRule


# ---------------------------------------------------------------------------
# Custom rule implementations for testing
# ---------------------------------------------------------------------------

class AlwaysBlockRule(SymbolicRule):
    """A test rule that always triggers a BLOCK verdict."""

    @property
    def rule_id(self) -> str:
        return "test_always_block"

    @property
    def priority(self) -> int:
        return 0

    def evaluate(self, inp: SymbolicInput) -> RuleEvaluation:
        return RuleEvaluation(
            triggered=True,
            rule_id=self.rule_id,
            action=Verdict.BLOCK,
            reason="Test rule: always block",
        )


class AlwaysAllowRule(SymbolicRule):
    """A test rule that never triggers."""

    @property
    def rule_id(self) -> str:
        return "test_always_allow"

    @property
    def priority(self) -> int:
        return 10

    def evaluate(self, inp: SymbolicInput) -> RuleEvaluation:
        return RuleEvaluation(
            triggered=False,
            rule_id=self.rule_id,
            action=Verdict.ALLOW,
            reason="Test rule: always allow",
        )


class ConditionalRule(SymbolicRule):
    """A test rule that blocks only when veto flags are present."""

    @property
    def rule_id(self) -> str:
        return "test_conditional"

    @property
    def priority(self) -> int:
        return 5

    def evaluate(self, inp: SymbolicInput) -> RuleEvaluation:
        if inp.has_veto_flags:
            return RuleEvaluation(
                triggered=True,
                rule_id=self.rule_id,
                action=Verdict.BLOCK,
                reason="Veto flags detected",
                evidence={"veto_ids": inp.veto_flag_ids},
            )
        return RuleEvaluation(
            triggered=False,
            rule_id=self.rule_id,
            action=Verdict.ALLOW,
            reason="No veto flags",
        )


# ---------------------------------------------------------------------------
# Helper to build a standard SymbolicInput for testing
# ---------------------------------------------------------------------------

def _make_input(
    *,
    has_veto: bool = False,
    veto_ids: list[str] | None = None,
) -> SymbolicInput:
    return SymbolicInput(
        has_veto_flags=has_veto,
        veto_flag_ids=veto_ids or [],
        instruction_in_non_prompt=False,
        source_surface=InputSurface.USER_PROMPT,
        source_trust_level=TrustLevel.UNTRUSTED,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_engine_accepts_custom_rule():
    """Engine can be constructed with a single custom rule."""
    engine = SymbolicVerificationEngine(rules=[AlwaysBlockRule()])
    assert engine.rule_count == 1


def test_engine_with_multiple_custom_rules():
    """Engine can be constructed with several custom rules."""
    rules = [AlwaysBlockRule(), AlwaysAllowRule(), ConditionalRule()]
    engine = SymbolicVerificationEngine(rules=rules)
    assert engine.rule_count == 3


def test_custom_block_rule_triggers():
    """Custom AlwaysBlockRule produces BLOCK verdict."""
    engine = SymbolicVerificationEngine(rules=[AlwaysBlockRule()])
    verdict, evaluations = engine.evaluate(_make_input())
    assert verdict == Verdict.BLOCK
    assert len(evaluations) == 1
    assert evaluations[0].triggered is True
    assert evaluations[0].rule_id == "test_always_block"


def test_custom_allow_rule_passes():
    """Custom AlwaysAllowRule produces ALLOW verdict."""
    engine = SymbolicVerificationEngine(rules=[AlwaysAllowRule()])
    verdict, evaluations = engine.evaluate(_make_input())
    assert verdict == Verdict.ALLOW
    assert len(evaluations) == 1
    assert evaluations[0].triggered is False


def test_custom_conditional_rule_with_veto():
    """ConditionalRule blocks when veto flags are present."""
    engine = SymbolicVerificationEngine(rules=[ConditionalRule()])
    inp = _make_input(has_veto=True, veto_ids=["VETO-001"])
    verdict, evaluations = engine.evaluate(inp)
    assert verdict == Verdict.BLOCK
    assert evaluations[0].triggered is True
    assert evaluations[0].evidence["veto_ids"] == ["VETO-001"]


def test_custom_conditional_rule_without_veto():
    """ConditionalRule allows when no veto flags are present."""
    engine = SymbolicVerificationEngine(rules=[ConditionalRule()])
    inp = _make_input(has_veto=False)
    verdict, evaluations = engine.evaluate(inp)
    assert verdict == Verdict.ALLOW
    assert evaluations[0].triggered is False


def test_engine_rules_sorted_by_priority():
    """Engine evaluates rules sorted by priority (lowest first)."""
    # AlwaysBlockRule has priority 0, ConditionalRule has 5, AlwaysAllowRule has 10
    rules = [AlwaysAllowRule(), AlwaysBlockRule(), ConditionalRule()]
    engine = SymbolicVerificationEngine(rules=rules)
    _, evaluations = engine.evaluate(_make_input())
    rule_ids = [e.rule_id for e in evaluations]
    assert rule_ids == ["test_always_block", "test_conditional", "test_always_allow"]


def test_engine_block_wins_over_allow():
    """If any rule triggers BLOCK, the final verdict is BLOCK."""
    rules = [AlwaysAllowRule(), AlwaysBlockRule()]
    engine = SymbolicVerificationEngine(rules=rules)
    verdict, _ = engine.evaluate(_make_input())
    assert verdict == Verdict.BLOCK


def test_engine_all_rules_evaluated_for_audit():
    """All rules are evaluated even after a BLOCK, for audit completeness."""
    rules = [AlwaysBlockRule(), AlwaysAllowRule(), ConditionalRule()]
    engine = SymbolicVerificationEngine(rules=rules)
    _, evaluations = engine.evaluate(_make_input())
    assert len(evaluations) == 3


def test_replace_entire_ruleset():
    """Engine can be fully swapped to a new custom ruleset."""
    # Start with default rules
    engine_default = SymbolicVerificationEngine()
    default_count = engine_default.rule_count

    # Replace with single custom rule
    engine_custom = SymbolicVerificationEngine(rules=[AlwaysAllowRule()])
    assert engine_custom.rule_count == 1
    assert engine_custom.rule_count != default_count or default_count == 1

    # Verify the custom engine uses only the custom rule
    _, evaluations = engine_custom.evaluate(_make_input())
    assert len(evaluations) == 1
    assert evaluations[0].rule_id == "test_always_allow"
