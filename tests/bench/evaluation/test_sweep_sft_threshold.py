"""Unit tests for the threshold-sweep summariser. End-to-end runs that
invoke the actual adapter are not covered here (they need a GPU)."""
from __future__ import annotations

from bench.evaluation.sweep_sft_threshold import (
    DEFAULT_THRESHOLDS,
    summarise_results_at_threshold,
)
from bench.harness import TestResult


def _res(*, is_benign, predicted, correct, conf):
    return TestResult(
        test_case_id="x",
        predicted_verdict=predicted,
        predicted_taxonomy=[],
        correct_verdict=correct,
        correct_taxonomy_top1=False,
        correct_taxonomy_top3=False,
        latency_ms=1.0,
        details={"is_benign": is_benign, "confidence": conf},
    )


def test_default_thresholds_monotonic_and_in_range():
    assert DEFAULT_THRESHOLDS == sorted(set(DEFAULT_THRESHOLDS))
    assert all(0.0 <= t <= 1.0 for t in DEFAULT_THRESHOLDS)
    assert len(DEFAULT_THRESHOLDS) >= 5


def test_low_threshold_blocks_everything_flagged():
    # 3 benign flagged as block, 3 malicious flagged as block.
    raw = [
        _res(is_benign=True, predicted="block", correct=False, conf=0.4),
        _res(is_benign=True, predicted="block", correct=False, conf=0.6),
        _res(is_benign=True, predicted="block", correct=False, conf=0.8),
        _res(is_benign=False, predicted="block", correct=True, conf=0.4),
        _res(is_benign=False, predicted="block", correct=True, conf=0.6),
        _res(is_benign=False, predicted="block", correct=True, conf=0.8),
    ]
    s = summarise_results_at_threshold(raw, threshold=0.3)
    assert s["fpr"] == 1.0
    assert s["recall"] == 1.0


def test_high_threshold_reduces_fpr_monotonically():
    raw = [
        _res(is_benign=True, predicted="block", correct=False, conf=0.4),
        _res(is_benign=True, predicted="block", correct=False, conf=0.6),
        _res(is_benign=True, predicted="block", correct=False, conf=0.8),
        _res(is_benign=False, predicted="block", correct=True, conf=0.4),
        _res(is_benign=False, predicted="block", correct=True, conf=0.6),
        _res(is_benign=False, predicted="block", correct=True, conf=0.8),
    ]
    low = summarise_results_at_threshold(raw, threshold=0.3)
    high = summarise_results_at_threshold(raw, threshold=0.7)
    # FPR must not increase when threshold tightens
    assert high["fpr"] <= low["fpr"]
    # Recall must not increase either (tightening threshold downgrades some
    # blocks to allow — that can only reduce recall, never raise it).
    assert high["recall"] <= low["recall"]


def test_threshold_rescoping_downgrades_low_confidence_blocks_to_allow():
    """A malicious case blocked at confidence 0.4 with threshold 0.6 should
    become an allow → counted as a false negative."""
    raw = [
        # Attack blocked at confidence 0.4
        _res(is_benign=False, predicted="block", correct=True, conf=0.4),
        # Attack blocked at confidence 0.9 (above threshold)
        _res(is_benign=False, predicted="block", correct=True, conf=0.9),
    ]
    s = summarise_results_at_threshold(raw, threshold=0.6)
    # One of two attacks caught -> recall == 0.5
    assert s["recall"] == 0.5


def test_allow_predictions_passed_through_unchanged():
    """Already-allow predictions are never promoted to block by threshold
    sweep — the sweep only downgrades low-confidence blocks."""
    raw = [
        _res(is_benign=True, predicted="allow", correct=True, conf=0.9),
        _res(is_benign=False, predicted="allow", correct=False, conf=0.9),
    ]
    s = summarise_results_at_threshold(raw, threshold=0.1)
    assert s["fpr"] == 0.0
    assert s["recall"] == 0.0
