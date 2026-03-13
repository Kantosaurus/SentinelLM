"""Symbolic verification rules."""

from sentinellm.symbolic.rules.base import RuleEvaluation, SymbolicRule
from sentinellm.symbolic.rules.instruction_hierarchy import InstructionHierarchyRule
from sentinellm.symbolic.rules.lexical_veto import LexicalVetoRule
from sentinellm.symbolic.rules.monotonic_risk import MonotonicRiskRule
from sentinellm.symbolic.rules.rate_anomaly import RateAnomalyRule
from sentinellm.symbolic.rules.surface_authority import SurfaceAuthorityRule


def get_default_rules() -> list[SymbolicRule]:
    """Return the five default symbolic rules in priority order."""
    return [
        LexicalVetoRule(),
        InstructionHierarchyRule(),
        SurfaceAuthorityRule(),
        MonotonicRiskRule(),
        RateAnomalyRule(),
    ]


__all__ = [
    "InstructionHierarchyRule",
    "LexicalVetoRule",
    "MonotonicRiskRule",
    "RateAnomalyRule",
    "RuleEvaluation",
    "SurfaceAuthorityRule",
    "SymbolicRule",
    "get_default_rules",
]
