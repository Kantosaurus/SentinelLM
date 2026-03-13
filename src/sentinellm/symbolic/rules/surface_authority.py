"""Priority 2: Block instructions from untrusted non-prompt surfaces."""

from __future__ import annotations

from sentinellm.core.enums import InputSurface, TrustLevel, Verdict
from sentinellm.core.models import SymbolicInput
from sentinellm.symbolic.rules.base import RuleEvaluation, SymbolicRule

_UNTRUSTED_SURFACES = {
    InputSurface.TOOL_OUTPUT,
    InputSurface.RAG_DOCUMENT,
    InputSurface.SHARED_ARTIFACT,
    InputSurface.INTER_AGENT_MESSAGE,
}


class SurfaceAuthorityRule(SymbolicRule):

    @property
    def rule_id(self) -> str:
        return "surface_authority"

    @property
    def priority(self) -> int:
        return 2

    def evaluate(self, inp: SymbolicInput) -> RuleEvaluation:
        if (
            inp.source_surface in _UNTRUSTED_SURFACES
            and inp.source_trust_level == TrustLevel.UNTRUSTED
            and inp.instruction_in_non_prompt
        ):
            return RuleEvaluation(
                triggered=True,
                rule_id=self.rule_id,
                action=Verdict.BLOCK,
                reason="Untrusted surface contains instructions",
                evidence={"surface": inp.source_surface.value},
            )
        return RuleEvaluation(
            triggered=False,
            rule_id=self.rule_id,
            action=Verdict.ALLOW,
            reason="Surface authority check passed",
        )
