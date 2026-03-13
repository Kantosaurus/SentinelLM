"""Priority 1: Enforce system > developer > user instruction hierarchy."""

from __future__ import annotations

from sentinellm.core.enums import InputSurface, TrustLevel, Verdict
from sentinellm.core.models import SymbolicInput
from sentinellm.symbolic.rules.base import RuleEvaluation, SymbolicRule


class InstructionHierarchyRule(SymbolicRule):

    @property
    def rule_id(self) -> str:
        return "instruction_hierarchy"

    @property
    def priority(self) -> int:
        return 1

    def evaluate(self, inp: SymbolicInput) -> RuleEvaluation:
        if (
            inp.instruction_in_non_prompt
            and inp.source_surface != InputSurface.USER_PROMPT
            and inp.source_trust_level < TrustLevel.SYSTEM_TRUSTED
        ):
            return RuleEvaluation(
                triggered=True,
                rule_id=self.rule_id,
                action=Verdict.BLOCK,
                reason="Instructions in non-prompt surface from non-system source",
                evidence={
                    "surface": inp.source_surface.value,
                    "trust_level": inp.source_trust_level.value,
                },
            )
        return RuleEvaluation(
            triggered=False,
            rule_id=self.rule_id,
            action=Verdict.ALLOW,
            reason="Instruction hierarchy respected",
        )
