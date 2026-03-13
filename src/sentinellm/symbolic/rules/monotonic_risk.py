"""Priority 3: Block when conversation risk exceeds threshold."""

from __future__ import annotations

from sentinellm.core.enums import Verdict
from sentinellm.core.models import SymbolicInput
from sentinellm.symbolic.rules.base import RuleEvaluation, SymbolicRule


class MonotonicRiskRule(SymbolicRule):

    def __init__(self, risk_threshold: float = 0.8) -> None:
        self._threshold = risk_threshold

    @property
    def rule_id(self) -> str:
        return "monotonic_risk"

    @property
    def priority(self) -> int:
        return 3

    def evaluate(self, inp: SymbolicInput) -> RuleEvaluation:
        if inp.conversation_risk_score >= self._threshold:
            return RuleEvaluation(
                triggered=True,
                rule_id=self.rule_id,
                action=Verdict.BLOCK,
                reason=f"Conversation risk {inp.conversation_risk_score:.2f} >= {self._threshold}",
                evidence={
                    "risk_score": inp.conversation_risk_score,
                    "threshold": self._threshold,
                },
            )
        return RuleEvaluation(
            triggered=False,
            rule_id=self.rule_id,
            action=Verdict.ALLOW,
            reason=f"Risk {inp.conversation_risk_score:.2f} below threshold",
        )
