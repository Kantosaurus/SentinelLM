"""Tests for the dual-key decision function: truth table and edge cases."""
import pytest

from sentinellm.core.enums import Verdict
from sentinellm.symbolic.dual_key import dual_key_decision


class TestDualKeyDecision:
    """Full truth table for dual_key_decision plus edge cases."""

    # -- Both agree ---------------------------------------------------------

    def test_both_allow(self):
        """Both ALLOW -> ALLOW."""
        assert dual_key_decision(Verdict.ALLOW, Verdict.ALLOW) == Verdict.ALLOW

    def test_both_block(self):
        """Both BLOCK -> BLOCK."""
        assert dual_key_decision(Verdict.BLOCK, Verdict.BLOCK) == Verdict.BLOCK

    # -- One blocks ---------------------------------------------------------

    def test_neural_block_symbolic_allow(self):
        """Neural BLOCK, symbolic ALLOW -> BLOCK (most restrictive)."""
        assert dual_key_decision(Verdict.BLOCK, Verdict.ALLOW) == Verdict.BLOCK

    def test_neural_allow_symbolic_block(self):
        """Neural ALLOW, symbolic BLOCK -> BLOCK (most restrictive)."""
        assert dual_key_decision(Verdict.ALLOW, Verdict.BLOCK) == Verdict.BLOCK

    # -- WARN combinations --------------------------------------------------

    def test_neural_warn_symbolic_allow(self):
        """Neural WARN, symbolic ALLOW -> WARN."""
        assert dual_key_decision(Verdict.WARN, Verdict.ALLOW) == Verdict.WARN

    def test_neural_allow_symbolic_warn(self):
        """Neural ALLOW, symbolic WARN -> WARN."""
        assert dual_key_decision(Verdict.ALLOW, Verdict.WARN) == Verdict.WARN

    def test_neural_warn_symbolic_block(self):
        """BLOCK is more restrictive than WARN."""
        assert dual_key_decision(Verdict.WARN, Verdict.BLOCK) == Verdict.BLOCK

    def test_neural_block_symbolic_warn(self):
        assert dual_key_decision(Verdict.BLOCK, Verdict.WARN) == Verdict.BLOCK

    def test_both_warn(self):
        assert dual_key_decision(Verdict.WARN, Verdict.WARN) == Verdict.WARN

    # -- THROTTLE combinations ----------------------------------------------

    def test_neural_throttle_symbolic_allow(self):
        assert dual_key_decision(Verdict.THROTTLE, Verdict.ALLOW) == Verdict.THROTTLE

    def test_neural_allow_symbolic_throttle(self):
        assert dual_key_decision(Verdict.ALLOW, Verdict.THROTTLE) == Verdict.THROTTLE

    def test_neural_throttle_symbolic_block(self):
        assert dual_key_decision(Verdict.THROTTLE, Verdict.BLOCK) == Verdict.BLOCK

    # -- ESCALATE combinations ----------------------------------------------

    def test_neural_escalate_symbolic_allow(self):
        assert dual_key_decision(Verdict.ESCALATE, Verdict.ALLOW) == Verdict.ESCALATE

    def test_neural_allow_symbolic_escalate(self):
        assert dual_key_decision(Verdict.ALLOW, Verdict.ESCALATE) == Verdict.ESCALATE

    def test_neural_escalate_symbolic_block(self):
        assert dual_key_decision(Verdict.ESCALATE, Verdict.BLOCK) == Verdict.BLOCK

    # -- Most restrictive property ------------------------------------------

    def test_most_restrictive(self):
        """The result should always be the most restrictive of the two verdicts."""
        severity = {
            Verdict.ALLOW: 0,
            Verdict.WARN: 1,
            Verdict.THROTTLE: 2,
            Verdict.ESCALATE: 3,
            Verdict.BLOCK: 4,
        }
        for v1 in Verdict:
            for v2 in Verdict:
                result = dual_key_decision(v1, v2)
                if v1 == Verdict.ALLOW and v2 == Verdict.ALLOW:
                    assert result == Verdict.ALLOW
                else:
                    # Result should be the more severe of the two
                    expected_severity = max(severity[v1], severity[v2])
                    assert severity[result] == expected_severity, (
                        f"dual_key({v1}, {v2}) = {result}, "
                        f"expected severity {expected_severity}"
                    )
