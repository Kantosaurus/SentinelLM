# REQUIRES ML TRAINING INFRASTRUCTURE
"""Adaptive curriculum for directing red-team effort.

The :class:`AdaptiveCurriculum` tracks per-category detection rates
and dynamically allocates the red-team generation budget so that
weaker categories receive proportionally more adversarial attention.
"""

from __future__ import annotations

import logging
import math
from typing import Any

logger = logging.getLogger(__name__)


class AdaptiveCurriculum:
    """Adaptive budget allocation based on per-category performance.

    Categories with lower detection rates are assigned larger shares of
    the red-team generation budget.  This creates a feedback loop where
    the training process automatically focuses on the weakest areas.

    Args:
        categories: List of taxonomy category ids to track.
        initial_budget: Optional initial per-category budget allocation.
            If ``None``, budget is distributed uniformly.
    """

    def __init__(
        self,
        categories: list[str],
        initial_budget: dict[str, int] | None = None,
    ) -> None:
        if not categories:
            raise ValueError("At least one category is required.")

        self.categories = list(categories)
        self._detection_rates: dict[str, float] = {
            cat: 0.0 for cat in categories
        }
        self._weights: dict[str, float] = {
            cat: 1.0 / len(categories) for cat in categories
        }
        self._history: list[dict[str, Any]] = []

        if initial_budget is not None:
            self._last_budget = dict(initial_budget)
        else:
            self._last_budget: dict[str, int] = {}

    def update_from_evaluation(
        self,
        category_metrics: dict[str, dict[str, Any]],
    ) -> None:
        """Update internal weights based on evaluation results.

        Categories with lower detection rates receive higher weights
        (i.e., more red-team budget).  The weight for category *i* is
        proportional to ``(1 - detection_rate_i)``, ensuring that
        perfectly-defended categories receive minimal further testing
        while weak categories are hammered.

        Args:
            category_metrics: Per-category metrics as returned by
                :meth:`~sentinellm.training.blue_mode.BlueTeamEvaluator.get_category_metrics`.
                Each value must include a ``"detection_rate"`` key.
        """
        # Update detection rates for known categories.
        for cat in self.categories:
            if cat in category_metrics:
                rate = category_metrics[cat].get("detection_rate", 0.0)
                self._detection_rates[cat] = rate

        # Compute inverse-detection weights.
        # w_i = (1 - d_i) + floor_weight
        # The floor_weight ensures even well-defended categories get
        # occasional testing (regression detection).
        floor_weight = 0.05
        raw_weights: dict[str, float] = {}
        for cat in self.categories:
            d_i = self._detection_rates.get(cat, 0.0)
            raw_weights[cat] = (1.0 - d_i) + floor_weight

        # Normalise to sum to 1.
        total = sum(raw_weights.values())
        if total > 0:
            self._weights = {
                cat: w / total for cat, w in raw_weights.items()
            }
        else:
            # Fallback: uniform weights.
            n = len(self.categories)
            self._weights = {cat: 1.0 / n for cat in self.categories}

        # Record history for diagnostics.
        self._history.append({
            "detection_rates": dict(self._detection_rates),
            "weights": dict(self._weights),
        })

        logger.info(
            "Curriculum updated: %d categories, weakest=%s (rate=%.3f)",
            len(self.categories),
            min(self._detection_rates, key=self._detection_rates.get),
            min(self._detection_rates.values()),
        )

    def get_budget_allocation(
        self,
        total_budget: int,
    ) -> dict[str, int]:
        """Allocate a total budget across categories by weight.

        Each category receives ``floor(weight_i * total_budget)``
        attacks.  Any remainder from rounding is distributed to the
        weakest categories first.

        Args:
            total_budget: Total number of attacks to allocate.

        Returns:
            Mapping of category id to allocated attack count.
        """
        if total_budget <= 0:
            return {cat: 0 for cat in self.categories}

        # Initial allocation via floor.
        allocation: dict[str, int] = {}
        remainders: list[tuple[str, float]] = []

        for cat in self.categories:
            raw = self._weights.get(cat, 0.0) * total_budget
            floored = math.floor(raw)
            allocation[cat] = floored
            remainders.append((cat, raw - floored))

        # Distribute remainder to categories with the largest fractional
        # parts (which tend to be the weakest, since they have the
        # highest weights).
        remainder = total_budget - sum(allocation.values())
        remainders.sort(key=lambda x: x[1], reverse=True)
        for i in range(min(remainder, len(remainders))):
            allocation[remainders[i][0]] += 1

        self._last_budget = dict(allocation)
        return allocation

    def get_priority_categories(self, n: int = 5) -> list[str]:
        """Return the top *n* categories most in need of improvement.

        Ordered by ascending detection rate (weakest first).

        Args:
            n: Number of categories to return.

        Returns:
            List of category id strings.
        """
        ranked = sorted(
            self._detection_rates.items(),
            key=lambda pair: pair[1],
        )
        return [cat for cat, _rate in ranked[:n]]

    @property
    def detection_rates(self) -> dict[str, float]:
        """Current per-category detection rates."""
        return dict(self._detection_rates)

    @property
    def weights(self) -> dict[str, float]:
        """Current per-category budget weights."""
        return dict(self._weights)
