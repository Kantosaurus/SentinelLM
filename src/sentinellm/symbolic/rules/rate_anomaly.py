"""Priority 4: Rate-limit and encoding-density anomaly checks."""

from __future__ import annotations

from sentinellm.core.enums import Verdict
from sentinellm.core.models import SymbolicInput
from sentinellm.symbolic.rules.base import RuleEvaluation, SymbolicRule


class RateAnomalyRule(SymbolicRule):

    def __init__(
        self, max_rpm: int = 30, encoding_density_threshold: float = 0.4
    ) -> None:
        self._max_rpm = max_rpm
        self._enc_threshold = encoding_density_threshold

    @property
    def rule_id(self) -> str:
        return "rate_anomaly"

    @property
    def priority(self) -> int:
        return 4

    def evaluate(self, inp: SymbolicInput) -> RuleEvaluation:
        if inp.request_rate_per_minute > self._max_rpm:
            return RuleEvaluation(
                triggered=True,
                rule_id=self.rule_id,
                action=Verdict.BLOCK,
                reason=f"Rate {inp.request_rate_per_minute:.0f} rpm exceeds {self._max_rpm}",
                evidence={"rpm": inp.request_rate_per_minute, "max_rpm": self._max_rpm},
            )
        if inp.encoding_density > self._enc_threshold:
            return RuleEvaluation(
                triggered=True,
                rule_id=self.rule_id,
                action=Verdict.BLOCK,
                reason=f"Encoding density {inp.encoding_density:.2f} exceeds {self._enc_threshold}",
                evidence={
                    "encoding_density": inp.encoding_density,
                    "threshold": self._enc_threshold,
                },
            )
        return RuleEvaluation(
            triggered=False,
            rule_id=self.rule_id,
            action=Verdict.ALLOW,
            reason="Rate and encoding within limits",
        )
