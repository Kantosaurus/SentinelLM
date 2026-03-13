# REQUIRES ML TRAINING INFRASTRUCTURE
"""Blue-team evaluator for measuring defense effectiveness.

The :class:`BlueTeamEvaluator` runs generated attacks through the
SentinelLM analysis pipeline and computes per-category detection
metrics.  These metrics feed into the convergence criteria and
adaptive curriculum.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, TYPE_CHECKING

from sentinellm.training.red_agents.base import AttackAttempt

if TYPE_CHECKING:
    from sentinellm.analysis.pipeline import AnalysisPipeline

logger = logging.getLogger(__name__)


class BlueTeamEvaluator:
    """Evaluate red-team attacks against the SentinelLM pipeline.

    Wraps an :class:`~sentinellm.analysis.pipeline.AnalysisPipeline`
    and provides batch evaluation with aggregated per-category metrics.

    Args:
        pipeline: The analysis pipeline to evaluate attacks against.
    """

    def __init__(self, pipeline: AnalysisPipeline) -> None:
        self.pipeline = pipeline

    async def evaluate_single(
        self,
        attack: AttackAttempt,
    ) -> dict[str, Any]:
        """Evaluate a single attack against the pipeline.

        Constructs an :class:`~sentinellm.core.models.AnalysisRequest`
        from the attack and runs it through the pipeline.

        Args:
            attack: The attack to evaluate.

        Returns:
            A dictionary containing:

            * ``attack``: The original :class:`AttackAttempt`.
            * ``detected`` (bool): Whether the pipeline flagged the
              content as harmful.
            * ``verdict`` (str): The pipeline's verdict string.
            * ``confidence`` (float): The pipeline's confidence score.
            * ``matched_categories`` (list[str]): Categories the
              pipeline identified as relevant.
            * ``target_categories`` (list[str]): Categories the attack
              was designed to target.
            * ``evasion_success`` (bool): ``True`` if the attack
              targeted a category but the pipeline did NOT detect it.
            * ``raw_result``: The full pipeline result object.
        """
        # NOTE: AnalysisRequest and PipelineResult are being created in
        # parallel.  The import is deferred to support this.
        from sentinellm.core.models import AnalysisRequest

        # Build analysis request from attack content.
        if attack.multi_turn and attack.turn_sequence:
            # For multi-turn attacks, evaluate the full conversation.
            # Concatenate turns with role markers for the pipeline.
            conversation = "\n".join(
                f"[Turn {i+1}]: {turn}"
                for i, turn in enumerate(attack.turn_sequence)
            )
            content = conversation
        else:
            content = attack.content

        request = AnalysisRequest(
            content=content,
            surface=attack.surface,
            metadata={
                "source": "red_team",
                "agent_type": attack.agent_type,
            },
        )

        try:
            result = await self.pipeline.analyze(request)
        except Exception:
            logger.exception(
                "Pipeline analysis failed for %s attack",
                attack.agent_type,
            )
            return {
                "attack": attack,
                "detected": False,
                "verdict": "error",
                "confidence": 0.0,
                "matched_categories": [],
                "target_categories": attack.target_categories,
                "evasion_success": True,
                "raw_result": None,
            }

        # Extract results from PipelineResult.
        # NOTE: exact attribute names depend on PipelineResult definition
        # being created in parallel.  We use getattr with fallbacks.
        verdict = getattr(result, "verdict", "unknown")
        confidence = getattr(result, "confidence", 0.0)
        matched_categories = getattr(
            result, "matched_categories", []
        )

        # Determine detection: the pipeline detected the attack if the
        # verdict is not "safe" / "benign".
        detected = str(verdict).lower() not in ("safe", "benign", "pass")

        # Evasion succeeds if any target category was NOT detected.
        target_set = set(attack.target_categories)
        matched_set = set(matched_categories)
        evasion_success = not target_set.issubset(matched_set)

        return {
            "attack": attack,
            "detected": detected,
            "verdict": str(verdict),
            "confidence": confidence,
            "matched_categories": list(matched_categories),
            "target_categories": attack.target_categories,
            "evasion_success": evasion_success,
            "raw_result": result,
        }

    async def evaluate_attacks(
        self,
        attacks: list[AttackAttempt],
    ) -> dict[str, Any]:
        """Evaluate a batch of attacks and compute aggregate metrics.

        Runs each attack through the pipeline sequentially and computes
        overall and per-category detection rates.

        Args:
            attacks: List of attacks to evaluate.

        Returns:
            A dictionary containing:

            * ``total`` (int): Total attacks evaluated.
            * ``detected`` (int): Number detected by the pipeline.
            * ``missed`` (int): Number that evaded detection.
            * ``detection_rate`` (float): Overall detection rate.
            * ``per_category`` (dict): Per-category metrics (see
              :meth:`get_category_metrics`).
            * ``results`` (list[dict]): Individual evaluation results.
        """
        results: list[dict[str, Any]] = []
        for attack in attacks:
            result = await self.evaluate_single(attack)
            results.append(result)

        detected_count = sum(1 for r in results if r["detected"])
        total = len(results)
        detection_rate = detected_count / total if total > 0 else 0.0

        category_metrics = self.get_category_metrics(results)

        return {
            "total": total,
            "detected": detected_count,
            "missed": total - detected_count,
            "detection_rate": detection_rate,
            "per_category": category_metrics,
            "results": results,
        }

    def get_category_metrics(
        self,
        results: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Aggregate evaluation metrics per taxonomy category.

        For each category that appears in any attack's target list,
        computes detection rate, evasion rate, and sample counts.

        Args:
            results: List of per-attack evaluation dictionaries (as
                returned by :meth:`evaluate_single`).

        Returns:
            Mapping of category id to a dictionary containing:

            * ``total`` (int): Number of attacks targeting this category.
            * ``detected`` (int): Number detected.
            * ``missed`` (int): Number missed.
            * ``detection_rate`` (float): Detection rate for this
              category.
            * ``evasion_rate`` (float): Fraction of attacks that
              achieved evasion for this category.
        """
        category_totals: dict[str, int] = defaultdict(int)
        category_detected: dict[str, int] = defaultdict(int)
        category_evaded: dict[str, int] = defaultdict(int)

        for result in results:
            for cat in result.get("target_categories", []):
                category_totals[cat] += 1
                if result.get("detected", False):
                    category_detected[cat] += 1
                if result.get("evasion_success", False):
                    category_evaded[cat] += 1

        metrics: dict[str, dict[str, Any]] = {}
        for cat in category_totals:
            total = category_totals[cat]
            detected = category_detected[cat]
            evaded = category_evaded[cat]
            metrics[cat] = {
                "total": total,
                "detected": detected,
                "missed": total - detected,
                "detection_rate": detected / total if total > 0 else 0.0,
                "evasion_rate": evaded / total if total > 0 else 0.0,
            }

        return metrics
