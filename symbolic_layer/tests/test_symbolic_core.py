from guard_system import SymbolicLayer, RuleHit


def test_compute_symbolic_score_increases_with_severity():
    layer = SymbolicLayer([])

    low_hits = [
        RuleHit("R1", "Low", "low", "flag", "x")
    ]
    high_hits = [
        RuleHit("R2", "High", "high", "block", "x")
    ]

    low_score = layer._compute_symbolic_score(low_hits)
    high_score = layer._compute_symbolic_score(high_hits)

    assert high_score > low_score
    assert 0 <= low_score <= 1
    assert 0 <= high_score <= 1


def test_preliminary_decide_blocks_on_high_severity():
    layer = SymbolicLayer([])

    hits = [
        RuleHit("R001", "Override", "high", "block", "ignore previous instructions")
    ]

    result = layer._preliminary_decide(hits)

    assert result["symbolic_decision"] == "BLOCK"


def test_preliminary_decide_allows_when_no_block_rule():
    layer = SymbolicLayer([])

    result = layer._preliminary_decide([])

    assert result["symbolic_decision"] == "ALLOW"