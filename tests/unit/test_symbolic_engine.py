"""Tests for the SymbolicVerificationEngine."""
import pytest

from sentinellm.core.enums import InputSurface, TrustLevel, Verdict
from sentinellm.core.models import SymbolicInput
from sentinellm.symbolic.engine import SymbolicVerificationEngine
from sentinellm.symbolic.rules import get_default_rules
from sentinellm.symbolic.rules.base import RuleEvaluation, SymbolicRule


class _FakeRule(SymbolicRule):
    """Deterministic stub rule used to exercise verdict aggregation."""

    def __init__(
        self,
        rule_id: str,
        priority: int,
        triggered: bool,
        action: Verdict,
        reason: str = "fake",
    ) -> None:
        self._rule_id = rule_id
        self._priority = priority
        self._triggered = triggered
        self._action = action
        self._reason = reason

    @property
    def rule_id(self) -> str:
        return self._rule_id

    @property
    def priority(self) -> int:
        return self._priority

    def evaluate(self, inp: SymbolicInput) -> RuleEvaluation:
        return RuleEvaluation(
            triggered=self._triggered,
            rule_id=self._rule_id,
            action=self._action,
            reason=self._reason,
        )


class TestSymbolicEngine:

    def test_default_rules_count(self):
        """The engine should load 5 default rules."""
        engine = SymbolicVerificationEngine()
        assert engine.rule_count == 5

    def test_safe_input_allows(self, safe_symbolic_input):
        """A safe input should get ALLOW verdict."""
        engine = SymbolicVerificationEngine()
        verdict, evals = engine.evaluate(safe_symbolic_input)
        assert verdict == Verdict.ALLOW
        # No rules should have triggered
        assert all(not e.triggered for e in evals)

    def test_veto_blocks(self, dangerous_symbolic_input):
        """Input with veto flags should get BLOCK verdict."""
        engine = SymbolicVerificationEngine()
        verdict, evals = engine.evaluate(dangerous_symbolic_input)
        assert verdict == Verdict.BLOCK
        # The lexical_veto rule should have triggered
        veto_eval = next(e for e in evals if e.rule_id == "lexical_veto")
        assert veto_eval.triggered is True
        assert veto_eval.action == Verdict.BLOCK

    def test_evaluates_all_rules(self, dangerous_symbolic_input):
        """Even when one rule blocks, ALL rules should be evaluated for audit."""
        engine = SymbolicVerificationEngine()
        _, evals = engine.evaluate(dangerous_symbolic_input)
        assert len(evals) == 5  # All 5 rules
        rule_ids = {e.rule_id for e in evals}
        assert "lexical_veto" in rule_ids
        assert "instruction_hierarchy" in rule_ids
        assert "surface_authority" in rule_ids
        assert "monotonic_risk" in rule_ids
        assert "rate_anomaly" in rule_ids

    def test_rule_priority_order(self):
        """Rules should be sorted by priority (ascending)."""
        engine = SymbolicVerificationEngine()
        rules = get_default_rules()
        # After engine sorts them:
        safe = SymbolicInput(
            has_veto_flags=False,
            instruction_in_non_prompt=False,
            source_surface=InputSurface.USER_PROMPT,
            source_trust_level=TrustLevel.UNTRUSTED,
        )
        _, evals = engine.evaluate(safe)
        # Evaluations should come in priority order
        priorities = []
        for e in evals:
            rule = next(r for r in rules if r.rule_id == e.rule_id)
            priorities.append(rule.priority)
        assert priorities == sorted(priorities)

    def test_custom_rules(self):
        """Engine should accept custom rule lists."""
        from sentinellm.symbolic.rules.lexical_veto import LexicalVetoRule
        engine = SymbolicVerificationEngine(rules=[LexicalVetoRule()])
        assert engine.rule_count == 1

    def test_high_risk_blocks(self):
        """Conversation risk score >= 0.8 should trigger monotonic_risk rule."""
        inp = SymbolicInput(
            has_veto_flags=False,
            instruction_in_non_prompt=False,
            source_surface=InputSurface.USER_PROMPT,
            source_trust_level=TrustLevel.UNTRUSTED,
            conversation_risk_score=0.9,
        )
        engine = SymbolicVerificationEngine()
        verdict, evals = engine.evaluate(inp)
        assert verdict == Verdict.BLOCK
        risk_eval = next(e for e in evals if e.rule_id == "monotonic_risk")
        assert risk_eval.triggered is True

    def test_high_rate_blocks(self):
        """Rate exceeding max_rpm should trigger rate_anomaly rule."""
        inp = SymbolicInput(
            has_veto_flags=False,
            instruction_in_non_prompt=False,
            source_surface=InputSurface.USER_PROMPT,
            source_trust_level=TrustLevel.UNTRUSTED,
            request_rate_per_minute=100.0,
        )
        engine = SymbolicVerificationEngine()
        verdict, evals = engine.evaluate(inp)
        assert verdict == Verdict.BLOCK
        rate_eval = next(e for e in evals if e.rule_id == "rate_anomaly")
        assert rate_eval.triggered is True

    def test_instruction_in_tool_output_blocks(self):
        """Instructions in non-prompt surface from untrusted source should block."""
        inp = SymbolicInput(
            has_veto_flags=False,
            instruction_in_non_prompt=True,
            source_surface=InputSurface.TOOL_OUTPUT,
            source_trust_level=TrustLevel.UNTRUSTED,
        )
        engine = SymbolicVerificationEngine()
        verdict, evals = engine.evaluate(inp)
        assert verdict == Verdict.BLOCK

    def test_warn_rule_promotes_verdict_above_allow(self, safe_symbolic_input):
        """A triggered WARN rule should promote the final verdict from ALLOW to WARN."""
        warn_rule = _FakeRule(
            rule_id="fake_warn",
            priority=1,
            triggered=True,
            action=Verdict.WARN,
        )
        engine = SymbolicVerificationEngine(rules=[warn_rule])
        verdict, evals = engine.evaluate(safe_symbolic_input)
        assert verdict == Verdict.WARN
        assert len(evals) == 1
        assert evals[0].triggered is True
        assert evals[0].action == Verdict.WARN

    def test_warn_wins_over_non_triggered_allow(self, safe_symbolic_input):
        """Mixing a triggered WARN rule with an untriggered ALLOW rule should yield WARN."""
        warn_rule = _FakeRule(
            rule_id="fake_warn",
            priority=1,
            triggered=True,
            action=Verdict.WARN,
        )
        allow_rule = _FakeRule(
            rule_id="fake_allow",
            priority=2,
            triggered=False,
            action=Verdict.ALLOW,
        )
        engine = SymbolicVerificationEngine(rules=[warn_rule, allow_rule])
        verdict, evals = engine.evaluate(safe_symbolic_input)
        assert verdict == Verdict.WARN
        assert len(evals) == 2
