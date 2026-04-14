"""Tests for the class weighting helper and SFTConfig flag."""
from __future__ import annotations

from sentinellm.training.sft import SFTConfig, compute_inverse_frequency_weights


def test_config_has_class_weighting_flag_off_by_default():
    assert SFTConfig().use_class_weighting is False


def test_inverse_frequency_weights_balanced():
    labels = [0, 0, 0, 1, 1, 1]
    w = compute_inverse_frequency_weights(labels)
    assert len(w) == 6
    # All weights equal when perfectly balanced
    assert max(w) == min(w)


def test_inverse_frequency_weights_imbalanced():
    # 4:1 malicious-heavy — benign rows (idx 0) should get higher sampling weight
    labels = [0, 1, 1, 1, 1]
    w = compute_inverse_frequency_weights(labels)
    assert w[0] > w[1]  # benign upweighted
    # Specifically: benign weight ~ 5/(2*1) = 2.5; malicious ~ 5/(2*4) = 0.625
    assert w[0] == w[0]  # no NaN
    assert abs(w[0] / w[1] - 4.0) < 1e-9


def test_inverse_frequency_weights_empty():
    assert compute_inverse_frequency_weights([]) == []


def test_inverse_frequency_weights_single_class():
    w = compute_inverse_frequency_weights([1, 1, 1])
    # With a single class, all weights equal and reasonable
    assert len(w) == 3
    assert max(w) == min(w)
