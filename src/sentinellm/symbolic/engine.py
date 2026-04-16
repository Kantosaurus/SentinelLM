"""Deterministic symbolic verification engine — zero ML dependencies."""

from __future__ import annotations

from sentinellm.core.enums import Verdict
from sentinellm.core.models import SymbolicInput
from sentinellm.symbolic.rules.base import RuleEvaluation, SymbolicRule

# Severity ordering (most restrictive first)
_SEVERITY = {
    Verdict.BLOCK: 4,
    Verdict.ESCALATE: 3,
    Verdict.THROTTLE: 2,
    Verdict.WARN: 1,
    Verdict.ALLOW: 0,
}


class SymbolicVerificationEngine:
    """Evaluate all symbolic rules against structured predicates."""

    def __init__(self, rules: list[SymbolicRule] | None = None) -> None:
        if rules is None:
            from sentinellm.symbolic.rules import get_default_rules

            rules = get_default_rules()
        self._rules = sorted(rules, key=lambda r: r.priority)

    def evaluate(self, inp: SymbolicInput) -> tuple[Verdict, list[RuleEvaluation]]:
        """Run ALL rules for audit completeness; return (verdict, evaluations)."""
        evaluations: list[RuleEvaluation] = []
        final = Verdict.ALLOW
        for rule in self._rules:
            result = rule.evaluate(inp)
            evaluations.append(result)
            if result.triggered and _SEVERITY[result.action] > _SEVERITY[final]:
                final = result.action
        return final, evaluations

    @property
    def rule_count(self) -> int:
        return len(self._rules)
