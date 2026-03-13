"""Tests for the adversarial training convergence criteria."""
from datetime import datetime

import pytest

from sentinellm.training.convergence import ConvergenceCriteria, IterationMetrics


def _make_metrics(iteration, detection_rates, novelty_scores, overall_dr, overall_novelty):
    return IterationMetrics(
        iteration=iteration,
        detection_rates=detection_rates,
        novelty_scores=novelty_scores,
        overall_detection_rate=overall_dr,
        overall_novelty=overall_novelty,
    )


class TestConvergenceCriteria:

    def test_insufficient_history(self):
        """With fewer than k+1 iterations, convergence should be False."""
        criteria = ConvergenceCriteria(tau=0.05, delta=0.15, k=3, epsilon=0.002)
        history = [
            _make_metrics(0, {"A": 0.8}, {"A": 0.1}, 0.8, 0.1),
            _make_metrics(1, {"A": 0.82}, {"A": 0.08}, 0.82, 0.08),
        ]
        result = criteria.check_convergence(history)
        assert result["converged"] is False
        assert "Insufficient history" in result["reasons"][0]

    def test_converged_stable(self):
        """Stable metrics for k consecutive iterations should converge."""
        criteria = ConvergenceCriteria(tau=0.05, delta=0.15, k=3, epsilon=0.002)
        # 4 data points = 3 transitions, all stable
        history = [
            _make_metrics(0, {"A": 0.95, "B": 0.90}, {"A": 0.05, "B": 0.05}, 0.925, 0.05),
            _make_metrics(1, {"A": 0.96, "B": 0.91}, {"A": 0.04, "B": 0.04}, 0.925, 0.04),
            _make_metrics(2, {"A": 0.96, "B": 0.91}, {"A": 0.03, "B": 0.03}, 0.925, 0.03),
            _make_metrics(3, {"A": 0.96, "B": 0.91}, {"A": 0.02, "B": 0.02}, 0.925, 0.02),
        ]
        result = criteria.check_convergence(history)
        assert result["converged"] is True

    def test_not_converged_improving(self):
        """If detection rates are still improving beyond tau, not converged."""
        criteria = ConvergenceCriteria(tau=0.05, delta=0.15, k=3, epsilon=0.002)
        history = [
            _make_metrics(0, {"A": 0.5}, {"A": 0.1}, 0.5, 0.1),
            _make_metrics(1, {"A": 0.6}, {"A": 0.08}, 0.6, 0.08),
            _make_metrics(2, {"A": 0.7}, {"A": 0.06}, 0.7, 0.06),
            _make_metrics(3, {"A": 0.8}, {"A": 0.04}, 0.8, 0.04),
        ]
        result = criteria.check_convergence(history)
        assert result["converged"] is False

    def test_not_converged_high_novelty(self):
        """If novelty scores remain above delta, not converged."""
        criteria = ConvergenceCriteria(tau=0.05, delta=0.15, k=3, epsilon=0.002)
        history = [
            _make_metrics(0, {"A": 0.95}, {"A": 0.3}, 0.95, 0.3),
            _make_metrics(1, {"A": 0.95}, {"A": 0.25}, 0.95, 0.25),
            _make_metrics(2, {"A": 0.95}, {"A": 0.2}, 0.95, 0.2),
            _make_metrics(3, {"A": 0.95}, {"A": 0.18}, 0.95, 0.18),
        ]
        result = criteria.check_convergence(history)
        assert result["converged"] is False

    def test_category_status_reported(self):
        """category_status should report per-category convergence."""
        criteria = ConvergenceCriteria(tau=0.05, delta=0.15, k=3, epsilon=0.002)
        history = [
            _make_metrics(0, {"A": 0.95, "B": 0.5}, {"A": 0.05, "B": 0.05}, 0.725, 0.05),
            _make_metrics(1, {"A": 0.96, "B": 0.6}, {"A": 0.04, "B": 0.04}, 0.78, 0.04),
            _make_metrics(2, {"A": 0.96, "B": 0.7}, {"A": 0.03, "B": 0.03}, 0.83, 0.03),
            _make_metrics(3, {"A": 0.96, "B": 0.8}, {"A": 0.02, "B": 0.02}, 0.88, 0.02),
        ]
        result = criteria.check_convergence(history)
        assert "A" in result["category_status"]
        assert "B" in result["category_status"]
        # A is stable (0.01 change or 0 change) -- converged
        assert result["category_status"]["A"] is True
        # B is still improving by 0.1 per iteration -- not converged
        assert result["category_status"]["B"] is False

    def test_weakest_categories(self):
        """get_weakest_categories should return categories with lowest detection rates."""
        criteria = ConvergenceCriteria()
        history = [
            _make_metrics(0, {"A": 0.95, "B": 0.60, "C": 0.75, "D": 0.40}, {}, 0.675, 0.0),
        ]
        weakest = criteria.get_weakest_categories(history, n=2)
        assert len(weakest) == 2
        assert weakest[0][0] == "D"  # lowest
        assert weakest[1][0] == "B"  # second lowest

    def test_weakest_categories_empty_history(self):
        criteria = ConvergenceCriteria()
        assert criteria.get_weakest_categories([], n=5) == []

    def test_check_category_convergence(self):
        """Check convergence for a single category."""
        criteria = ConvergenceCriteria(tau=0.05, delta=0.15, k=3, epsilon=0.002)
        history = [
            _make_metrics(0, {"A": 0.95}, {"A": 0.05}, 0.95, 0.05),
            _make_metrics(1, {"A": 0.96}, {"A": 0.04}, 0.96, 0.04),
            _make_metrics(2, {"A": 0.96}, {"A": 0.03}, 0.96, 0.03),
            _make_metrics(3, {"A": 0.96}, {"A": 0.02}, 0.96, 0.02),
        ]
        assert criteria.check_category_convergence("A", history) is True

    def test_check_category_convergence_insufficient_history(self):
        criteria = ConvergenceCriteria(tau=0.05, delta=0.15, k=3, epsilon=0.002)
        history = [
            _make_metrics(0, {"A": 0.95}, {"A": 0.05}, 0.95, 0.05),
        ]
        assert criteria.check_category_convergence("A", history) is False

    def test_invalid_params(self):
        """Invalid parameters should raise ValueError."""
        with pytest.raises(ValueError):
            ConvergenceCriteria(tau=-1)
        with pytest.raises(ValueError):
            ConvergenceCriteria(delta=0)
        with pytest.raises(ValueError):
            ConvergenceCriteria(k=0)
        with pytest.raises(ValueError):
            ConvergenceCriteria(epsilon=0)
