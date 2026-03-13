"""Priority 0: Hard block when lexical veto flags are present."""

from __future__ import annotations

from sentinellm.core.enums import Verdict
from sentinellm.core.models import SymbolicInput
from sentinellm.symbolic.rules.base import RuleEvaluation, SymbolicRule


class LexicalVetoRule(SymbolicRule):

    @property
    def rule_id(self) -> str:
        return "lexical_veto"

    @property
    def priority(self) -> int:
        return 0

    def evaluate(self, inp: SymbolicInput) -> RuleEvaluation:
        if inp.has_veto_flags:
            return RuleEvaluation(
                triggered=True,
                rule_id=self.rule_id,
                action=Verdict.BLOCK,
                reason="Lexical veto flags present — hard block",
                evidence={"veto_flag_ids": inp.veto_flag_ids},
            )
        return RuleEvaluation(
            triggered=False,
            rule_id=self.rule_id,
            action=Verdict.ALLOW,
            reason="No veto flags",
        )
