"""Dual-key decision: both neural and symbolic must agree for ALLOW."""

from __future__ import annotations

from sentinellm.core.enums import Verdict

# Severity ordering (most restrictive first)
_SEVERITY = {
    Verdict.BLOCK: 4,
    Verdict.ESCALATE: 3,
    Verdict.THROTTLE: 2,
    Verdict.WARN: 1,
    Verdict.ALLOW: 0,
}


def dual_key_decision(neural_verdict: Verdict, symbolic_verdict: Verdict) -> Verdict:
    """Most restrictive verdict wins. ALLOW only when both ALLOW."""
    if neural_verdict == Verdict.ALLOW and symbolic_verdict == Verdict.ALLOW:
        return Verdict.ALLOW
    # Return whichever is more severe
    if _SEVERITY[neural_verdict] >= _SEVERITY[symbolic_verdict]:
        return neural_verdict
    return symbolic_verdict
