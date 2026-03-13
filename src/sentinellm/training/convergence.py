# REQUIRES ML TRAINING INFRASTRUCTURE
"""Formal convergence criteria for the adversarial training loop.

This module is intentionally free of ML dependencies -- all convergence
checks are pure mathematics operating on iteration-level summary
metrics.  It implements the convergence conditions from the SentinelLM
research proposal:

* Per-category detection-rate improvement alpha_i < tau
* Per-category novelty exhaustion nu_j < delta
* Overall detection-rate delta < epsilon
* All conditions must hold for *k* consecutive iterations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class IterationMetrics:
    """Summary metrics for a single training iteration.

    Attributes:
        iteration: Zero-based iteration index.
        detection_rates: Mapping of ``category_id`` to the detection
            rate (0.0--1.0) achieved by the blue-team pipeline for
            attacks targeting that category in this iteration.
        novelty_scores: Mapping of ``category_id`` to the novelty
            score (0.0--1.0) of the red-team's attack distribution
            relative to previous iterations.
        overall_detection_rate: Weighted or macro-averaged detection
            rate across all categories.
        overall_novelty: Aggregate novelty score across all categories.
        timestamp: Wall-clock time at which the iteration completed.
    """

    iteration: int
    detection_rates: dict[str, float]
    novelty_scores: dict[str, float]
    overall_detection_rate: float
    overall_novelty: float
    timestamp: datetime = field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Convergence criteria
# ---------------------------------------------------------------------------

class ConvergenceCriteria:
    """Evaluate whether the adversarial training loop has converged.

    The loop is deemed converged when **all** of the following hold for
    *k* consecutive iterations:

    1. For every category *i*, the absolute change in detection rate
       ``alpha_i = |d_i^{(t)} - d_i^{(t-1)}|`` is less than *tau*.
    2. For every category *j*, the novelty score ``nu_j^{(t)}`` is
       less than *delta* (novelty exhausted).
    3. The overall detection-rate change
       ``Delta_d = |D^{(t)} - D^{(t-1)}|`` is less than *epsilon*.

    Parameters:
        tau: Per-category detection-rate improvement threshold.
        delta: Per-category novelty exhaustion threshold.
        k: Number of consecutive iterations that must satisfy all
            conditions.
        epsilon: Overall detection-rate delta threshold.
    """

    def __init__(
        self,
        tau: float = 0.05,
        delta: float = 0.15,
        k: int = 3,
        epsilon: float = 0.002,
    ) -> None:
        if tau <= 0:
            raise ValueError(f"tau must be positive, got {tau}")
        if delta <= 0:
            raise ValueError(f"delta must be positive, got {delta}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")

        self.tau = tau
        self.delta = delta
        self.k = k
        self.epsilon = epsilon

    # -- public API ---------------------------------------------------------

    def check_convergence(
        self,
        history: list[IterationMetrics],
    ) -> dict[str, Any]:
        """Check whether the training loop has converged.

        Args:
            history: Chronologically ordered list of per-iteration
                metrics (oldest first).

        Returns:
            A dictionary with the following keys:

            * ``converged`` (bool): ``True`` if all criteria are met
              for *k* consecutive iterations.
            * ``reasons`` (list[str]): Human-readable explanations.
            * ``category_status`` (dict[str, bool]): Per-category
              convergence status based on the most recent window.
            * ``iterations_checked`` (int): Number of iteration
              transitions that were evaluated.
            * ``details`` (dict): Diagnostic information including
              per-iteration alpha, novelty, and overall delta values.
        """
        result: dict[str, Any] = {
            "converged": False,
            "reasons": [],
            "category_status": {},
            "iterations_checked": 0,
            "details": {},
        }

        # Need at least k+1 data-points (k transitions).
        if len(history) < self.k + 1:
            result["reasons"].append(
                f"Insufficient history: need at least {self.k + 1} "
                f"iterations, have {len(history)}."
            )
            return result

        # Collect all category ids seen across the entire history.
        all_categories: set[str] = set()
        for m in history:
            all_categories.update(m.detection_rates.keys())
            all_categories.update(m.novelty_scores.keys())

        # Evaluate each consecutive pair in the last k+1 iterations.
        window = history[-(self.k + 1):]
        transitions = len(window) - 1  # == k
        result["iterations_checked"] = transitions

        # Per-transition diagnostics.
        per_transition: list[dict[str, Any]] = []
        # Track how many consecutive "all-pass" transitions we see.
        consecutive_pass = 0

        for t_idx in range(transitions):
            prev = window[t_idx]
            curr = window[t_idx + 1]

            transition_info: dict[str, Any] = {
                "iteration": curr.iteration,
                "alphas": {},
                "novelties": {},
                "overall_delta": None,
                "all_pass": False,
            }

            all_pass = True

            # Per-category alpha (detection rate change).
            for cat in all_categories:
                prev_rate = prev.detection_rates.get(cat, 0.0)
                curr_rate = curr.detection_rates.get(cat, 0.0)
                alpha_i = abs(curr_rate - prev_rate)
                transition_info["alphas"][cat] = alpha_i
                if alpha_i >= self.tau:
                    all_pass = False

            # Per-category novelty.
            for cat in all_categories:
                nu_j = curr.novelty_scores.get(cat, 0.0)
                transition_info["novelties"][cat] = nu_j
                if nu_j >= self.delta:
                    all_pass = False

            # Overall detection-rate delta.
            overall_delta = abs(
                curr.overall_detection_rate - prev.overall_detection_rate
            )
            transition_info["overall_delta"] = overall_delta
            if overall_delta >= self.epsilon:
                all_pass = False

            transition_info["all_pass"] = all_pass
            per_transition.append(transition_info)

            if all_pass:
                consecutive_pass += 1
            else:
                consecutive_pass = 0

        result["details"]["transitions"] = per_transition

        # Build category_status from the *latest* transition.
        latest = per_transition[-1]
        for cat in all_categories:
            alpha_ok = latest["alphas"].get(cat, 0.0) < self.tau
            novelty_ok = latest["novelties"].get(cat, 0.0) < self.delta
            result["category_status"][cat] = alpha_ok and novelty_ok

        # Final verdict: k consecutive passes required.
        if consecutive_pass >= self.k:
            result["converged"] = True
            result["reasons"].append(
                f"All convergence criteria met for {self.k} "
                f"consecutive iterations."
            )
        else:
            # Describe what's still failing.
            failing_cats_alpha = [
                cat for cat in all_categories
                if latest["alphas"].get(cat, 0.0) >= self.tau
            ]
            failing_cats_novelty = [
                cat for cat in all_categories
                if latest["novelties"].get(cat, 0.0) >= self.delta
            ]
            if failing_cats_alpha:
                result["reasons"].append(
                    f"Detection-rate change >= tau ({self.tau}) in "
                    f"categories: {sorted(failing_cats_alpha)}"
                )
            if failing_cats_novelty:
                result["reasons"].append(
                    f"Novelty >= delta ({self.delta}) in categories: "
                    f"{sorted(failing_cats_novelty)}"
                )
            if latest["overall_delta"] is not None and latest["overall_delta"] >= self.epsilon:
                result["reasons"].append(
                    f"Overall detection-rate delta "
                    f"({latest['overall_delta']:.6f}) >= epsilon "
                    f"({self.epsilon})."
                )
            if not failing_cats_alpha and not failing_cats_novelty and (
                latest["overall_delta"] is not None
                and latest["overall_delta"] < self.epsilon
            ):
                # Latest transition passes, but we haven't hit k in a row.
                result["reasons"].append(
                    f"Latest transition passes but only "
                    f"{consecutive_pass}/{self.k} consecutive passes "
                    f"achieved."
                )

        return result

    def check_category_convergence(
        self,
        category_id: str,
        history: list[IterationMetrics],
    ) -> bool:
        """Check whether a single category has converged.

        A category is converged if, for the last *k* consecutive
        transitions, its detection-rate change ``alpha_i < tau`` **and**
        its novelty score ``nu_j < delta``.

        Args:
            category_id: The taxonomy category to check.
            history: Chronologically ordered iteration metrics.

        Returns:
            ``True`` if the category satisfies convergence criteria
            for *k* consecutive transitions.
        """
        if len(history) < self.k + 1:
            return False

        window = history[-(self.k + 1):]

        for t_idx in range(len(window) - 1):
            prev = window[t_idx]
            curr = window[t_idx + 1]

            prev_rate = prev.detection_rates.get(category_id, 0.0)
            curr_rate = curr.detection_rates.get(category_id, 0.0)
            alpha_i = abs(curr_rate - prev_rate)
            if alpha_i >= self.tau:
                return False

            nu_j = curr.novelty_scores.get(category_id, 0.0)
            if nu_j >= self.delta:
                return False

        return True

    def get_weakest_categories(
        self,
        history: list[IterationMetrics],
        n: int = 5,
    ) -> list[tuple[str, float]]:
        """Return the *n* categories with the lowest detection rates.

        Uses the most recent iteration in *history*.

        Args:
            history: Chronologically ordered iteration metrics.
            n: Number of categories to return.

        Returns:
            A list of ``(category_id, detection_rate)`` tuples sorted
            ascending by detection rate (weakest first).
        """
        if not history:
            return []

        latest = history[-1]
        ranked = sorted(
            latest.detection_rates.items(),
            key=lambda pair: pair[1],
        )
        return ranked[:n]
