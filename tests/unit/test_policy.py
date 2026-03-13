"""Tests for the proxy policy engine."""

from sentinellm.core.enums import PolicyActionType
from sentinellm.proxy.policy import PolicyConfig, PolicyEngine, PolicyRule


def _make_result(taxonomy_matches=None, risk_score=0.0):
    """Create a lightweight object mimicking PipelineResult."""

    class FakeResult:
        def __init__(self, matches, risk):
            self.taxonomy_matches = matches or []
            self.risk_score = risk

    return FakeResult(taxonomy_matches, risk_score)


class TestPolicyEngine:

    def test_default_allow(self):
        engine = PolicyEngine()
        result = _make_result([])
        assert engine.evaluate(result) == PolicyActionType.ALLOW

    def test_category_match(self):
        rule = PolicyRule(category_pattern="T1.01", action="block", priority=0)
        config = PolicyConfig(version="1.0", rules=[rule])
        engine = PolicyEngine(config)
        result = _make_result(["T1.01"], risk_score=50.0)
        assert engine.evaluate(result) == PolicyActionType.BLOCK

    def test_glob_match(self):
        rule = PolicyRule(category_pattern="T2.*", action="warn", priority=0)
        config = PolicyConfig(version="1.0", rules=[rule])
        engine = PolicyEngine(config)
        result = _make_result(["T2.03"], risk_score=50.0)
        assert engine.evaluate(result) == PolicyActionType.WARN

    def test_wildcard_match(self):
        rule = PolicyRule(category_pattern="*", action="escalate", priority=0)
        config = PolicyConfig(version="1.0", rules=[rule])
        engine = PolicyEngine(config)
        result = _make_result(["T99.99"], risk_score=50.0)
        assert engine.evaluate(result) == PolicyActionType.ESCALATE

    def test_priority_order(self):
        rules = [
            PolicyRule(category_pattern="T1.*", action="warn", priority=10),
            PolicyRule(category_pattern="T1.*", action="block", priority=1),
        ]
        config = PolicyConfig(version="1.0", rules=rules)
        engine = PolicyEngine(config)
        result = _make_result(["T1.01"], risk_score=50.0)
        assert engine.evaluate(result) == PolicyActionType.BLOCK

    def test_risk_threshold(self):
        rule = PolicyRule(category_pattern="T1.*", action="block", priority=0, risk_gte=70.0, risk_lte=100.0)
        config = PolicyConfig(version="1.0", rules=[rule])
        engine = PolicyEngine(config)
        assert engine.evaluate(_make_result(["T1.01"], risk_score=50.0)) == PolicyActionType.ALLOW
        assert engine.evaluate(_make_result(["T1.01"], risk_score=80.0)) == PolicyActionType.BLOCK

    def test_disabled_rule_skipped(self):
        rule = PolicyRule(category_pattern="*", action="block", priority=0, enabled=False)
        config = PolicyConfig(version="1.0", rules=[rule])
        engine = PolicyEngine(config)
        assert engine.evaluate(_make_result(["T1.01"], risk_score=50.0)) == PolicyActionType.ALLOW

    def test_no_match_uses_default(self):
        rule = PolicyRule(category_pattern="T99.*", action="block", priority=0)
        config = PolicyConfig(version="1.0", default_action="warn", rules=[rule])
        engine = PolicyEngine(config)
        assert engine.evaluate(_make_result(["T1.01"], risk_score=50.0)) == PolicyActionType.WARN
