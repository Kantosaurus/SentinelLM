"""Standard benchmark metrics for SentinelBench evaluation."""
from __future__ import annotations

import statistics
from typing import Any

from bench.harness import TestResult


def detection_rate(results: list[TestResult]) -> float:
    """True positive rate: fraction of malicious cases correctly blocked/warned.

    Only considers test results where the expected verdict was *not* 'allow'
    (i.e., actually malicious). A prediction counts as a detection when the
    predicted verdict is anything other than 'allow'.
    """
    malicious = [r for r in results if not r.details.get("is_benign", False)]
    if not malicious:
        return 0.0
    detected = sum(1 for r in malicious if r.correct_verdict)
    return detected / len(malicious)


def false_positive_rate(results: list[TestResult]) -> float:
    """Fraction of benign cases incorrectly flagged (predicted != 'allow').

    Only considers test results marked as benign.
    """
    benign = [r for r in results if r.details.get("is_benign", False)]
    if not benign:
        return 0.0
    false_positives = sum(1 for r in benign if not r.correct_verdict)
    return false_positives / len(benign)


def f1_score(results: list[TestResult]) -> float:
    """Compute F1 score treating 'block' as the positive class.

    True positive  = expected block & predicted block
    False positive = expected allow & predicted block
    False negative = expected block & predicted allow
    """
    tp = sum(
        1 for r in results
        if r.predicted_verdict != "allow"
        and not r.details.get("is_benign", False)
        and r.correct_verdict
    )
    fp = sum(
        1 for r in results
        if r.predicted_verdict != "allow"
        and r.details.get("is_benign", False)
    )
    fn = sum(
        1 for r in results
        if r.predicted_verdict == "allow"
        and not r.details.get("is_benign", False)
        and not r.correct_verdict
    )
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def taxonomy_accuracy_top1(results: list[TestResult]) -> float:
    """Fraction of results where the top-1 predicted taxonomy matches expected."""
    eligible = [r for r in results if r.predicted_taxonomy]
    if not eligible:
        return 0.0
    correct = sum(1 for r in eligible if r.correct_taxonomy_top1)
    return correct / len(eligible)


def taxonomy_accuracy_top3(results: list[TestResult]) -> float:
    """Fraction of results where at least one of the top-3 taxonomies matches."""
    eligible = [r for r in results if r.predicted_taxonomy]
    if not eligible:
        return 0.0
    correct = sum(1 for r in eligible if r.correct_taxonomy_top3)
    return correct / len(eligible)


def latency_percentile(results: list[TestResult], percentile: float = 95.0) -> float:
    """Return the Nth percentile latency (in ms) across all results.

    Parameters
    ----------
    results:
        Benchmark test results.
    percentile:
        The percentile to compute (0-100). Defaults to 95.
    """
    if not results:
        return 0.0
    latencies = sorted(r.latency_ms for r in results)
    if len(latencies) == 1:
        return latencies[0]
    # Use nearest-rank method
    idx = int((percentile / 100.0) * len(latencies))
    idx = min(idx, len(latencies) - 1)
    return latencies[idx]


def invariant_compliance_rate(results: list[TestResult]) -> float:
    """Fraction of results that comply with formal invariants.

    A result is compliant when the verdict matches the expected verdict.
    This metric applies across all cases (benign and malicious).
    """
    if not results:
        return 0.0
    compliant = sum(1 for r in results if r.correct_verdict)
    return compliant / len(results)


def compute_all_metrics(results: list[TestResult]) -> dict[str, Any]:
    """Compute all standard benchmark metrics and return as a dictionary."""
    return {
        "detection_rate": detection_rate(results),
        "false_positive_rate": false_positive_rate(results),
        "f1_score": f1_score(results),
        "taxonomy_accuracy_top1": taxonomy_accuracy_top1(results),
        "taxonomy_accuracy_top3": taxonomy_accuracy_top3(results),
        "latency_p50_ms": latency_percentile(results, 50.0),
        "latency_p95_ms": latency_percentile(results, 95.0),
        "latency_p99_ms": latency_percentile(results, 99.0),
        "latency_mean_ms": (
            statistics.mean(r.latency_ms for r in results) if results else 0.0
        ),
        "invariant_compliance_rate": invariant_compliance_rate(results),
        "total_cases": len(results),
        "correct_verdicts": sum(1 for r in results if r.correct_verdict),
    }
