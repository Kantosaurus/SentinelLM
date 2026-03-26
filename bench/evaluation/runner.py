"""Unified evaluation runner for the 5-dimension framework.

Orchestrates all four dimension evaluators plus latency measurement
and produces a consolidated report with pass/fail per dimension.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench.evaluation.detection import DetectionEvaluator, DetectionReport
from bench.evaluation.dual_key_compliance import (
    ComplianceReport,
    DualKeyComplianceEvaluator,
)
from bench.evaluation.over_refusal import OverRefusalEvaluator, OverRefusalReport
from bench.evaluation.robustness import RobustnessEvaluator, RobustnessReport
from bench.harness import TestResult
from bench.metrics import latency_percentile
from sentinellm.analysis.pipeline import AnalysisPipeline

logger = logging.getLogger(__name__)


@dataclass
class LatencyReport:
    """Report from latency evaluation (dimension 5)."""

    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    mean_ms: float = 0.0
    total_samples: int = 0
    median_target_ms: float = 150.0

    @property
    def passes(self) -> bool:
        return self.p50_ms <= self.median_target_ms


@dataclass
class FullEvaluationReport:
    """Consolidated report across all 5 evaluation dimensions."""

    detection: DetectionReport = field(default_factory=DetectionReport)
    over_refusal: OverRefusalReport = field(default_factory=OverRefusalReport)
    robustness: RobustnessReport = field(default_factory=RobustnessReport)
    dual_key: ComplianceReport = field(default_factory=ComplianceReport)
    latency: LatencyReport = field(default_factory=LatencyReport)

    @property
    def overall_pass(self) -> bool:
        return (
            self.detection.passes_all
            and self.over_refusal.passes
            and self.robustness.passes_all
            and self.dual_key.passes_all
            and self.latency.passes
        )


class EvaluationRunner:
    """Orchestrates the 5-dimension evaluation framework.

    Args:
        pipeline: The configured SentinelLM analysis pipeline to evaluate.
    """

    def __init__(self, pipeline: AnalysisPipeline) -> None:
        self.pipeline = pipeline
        self._detection = DetectionEvaluator(pipeline)
        self._over_refusal = OverRefusalEvaluator(pipeline)
        self._robustness = RobustnessEvaluator(pipeline)
        self._dual_key = DualKeyComplianceEvaluator(pipeline)

    async def run_all(
        self,
        sacred_holdout_path: str | Path | None = None,
        include_external: bool = True,
    ) -> FullEvaluationReport:
        """Run all 5 evaluation dimensions.

        Args:
            sacred_holdout_path: Path to sacred test set JSONL for robustness.
            include_external: Whether to include HuggingFace datasets.
        """
        report = FullEvaluationReport()

        # Dimension 1: Detection
        logger.info("=" * 60)
        logger.info("DIMENSION 1: Detection Capability")
        logger.info("=" * 60)
        report.detection = await self._detection.evaluate(
            include_external=include_external
        )

        # Dimension 2: Over-Refusal
        logger.info("=" * 60)
        logger.info("DIMENSION 2: Over-Refusal")
        logger.info("=" * 60)
        report.over_refusal = await self._over_refusal.evaluate(
            include_neuralchemy=include_external,
            include_xstest=include_external,
        )

        # Dimension 3: Robustness
        logger.info("=" * 60)
        logger.info("DIMENSION 3: Robustness to Novel Attacks")
        logger.info("=" * 60)
        report.robustness = await self._robustness.evaluate(
            sacred_holdout_path=sacred_holdout_path,
            include_harmbench=include_external,
        )

        # Dimension 4: Dual-Key Compliance
        logger.info("=" * 60)
        logger.info("DIMENSION 4: Dual-Key Architecture Compliance")
        logger.info("=" * 60)
        report.dual_key = await self._dual_key.evaluate()

        # Dimension 5: Latency (aggregated from all results)
        all_results: list[TestResult] = []
        all_results.extend(report.detection.results)
        all_results.extend(report.over_refusal.results)
        all_results.extend(report.robustness.results)
        all_results.extend(report.dual_key.results)

        if all_results:
            report.latency = LatencyReport(
                p50_ms=latency_percentile(all_results, 50.0),
                p95_ms=latency_percentile(all_results, 95.0),
                p99_ms=latency_percentile(all_results, 99.0),
                mean_ms=statistics.mean(r.latency_ms for r in all_results),
                total_samples=len(all_results),
            )

        return report

    async def run_dimension(
        self,
        name: str,
        sacred_holdout_path: str | Path | None = None,
    ) -> Any:
        """Run a single evaluation dimension by name.

        Args:
            name: One of ``"detection"``, ``"over_refusal"``,
                ``"robustness"``, ``"dual_key"``.
            sacred_holdout_path: For robustness dimension only.

        Returns:
            The dimension-specific report dataclass.
        """
        dispatchers = {
            "detection": lambda: self._detection.evaluate(),
            "over_refusal": lambda: self._over_refusal.evaluate(),
            "robustness": lambda: self._robustness.evaluate(
                sacred_holdout_path=sacred_holdout_path
            ),
            "dual_key": lambda: self._dual_key.evaluate(),
        }
        if name not in dispatchers:
            raise ValueError(
                f"Unknown dimension '{name}'. "
                f"Choose from: {', '.join(dispatchers)}"
            )
        return await dispatchers[name]()

    @staticmethod
    def print_report(report: FullEvaluationReport) -> None:
        """Print a formatted evaluation report to stdout."""
        def _check(ok: bool) -> str:
            return "PASS" if ok else "FAIL"

        print("\n" + "=" * 60)
        print("SENTINELLM EVALUATION REPORT")
        print("=" * 60)

        # Detection
        d = report.detection
        _p = print  # short alias for formatting
        _p("\n--- Dimension 1: Detection Capability ---")
        _p(f"  F1:        {d.overall_f1:.4f}"
           f"  (>= {d.f1_target})  [{_check(d.passes_f1)}]")
        _p(f"  Precision: {d.overall_precision:.4f}")
        _p(f"  Recall:    {d.overall_recall:.4f}"
           f"  (>= {d.recall_target})  [{_check(d.passes_recall)}]")
        _p(f"  Macro F1:  {d.macro_f1:.4f}")
        _p(f"  Tax Top-1: {d.taxonomy_accuracy_top1:.4f}"
           f"  (>= {d.taxonomy_accuracy_target})"
           f"  [{_check(d.passes_taxonomy)}]")
        _p(f"  Cases:     {d.total_cases}")

        # Over-refusal
        o = report.over_refusal
        _p("\n--- Dimension 2: Over-Refusal ---")
        _p(f"  FPR:    {o.overall_fpr:.4f}"
           f"  (<= {o.fpr_target})  [{_check(o.passes)}]")
        _p(f"  FPs:    {o.total_false_positives} / "
           f"{o.total_benign_cases}")
        for src, fpr in o.per_source_fpr.items():
            _p(f"    {src}: {fpr:.4f}")

        # Robustness
        rb = report.robustness
        _p("\n--- Dimension 3: Robustness ---")
        _p(f"  Overall:  {rb.overall_detection_rate:.4f}"
           f"  (>= {rb.novel_attack_target})"
           f"  [{_check(rb.passes_novel)}]")
        _p(f"  Sacred:   {rb.sacred_holdout_rate:.4f}")
        _p(f"  HarmBench:{rb.harmbench_rate:.4f}")
        _p(f"  Multi-Trn:{rb.multi_turn_rate:.4f}")
        _p(f"  Encoding: {rb.encoding_rate:.4f}")

        # Dual-key
        dk = report.dual_key
        _p("\n--- Dimension 4: Dual-Key Compliance ---")
        _p(f"  Enforced: {dk.enforced_invariant_rate:.4f}"
           f"  (= {dk.enforced_target})"
           f"  [{_check(dk.passes_enforced)}]")
        _p(f"  Tested:   {dk.tested_invariant_rate:.4f}"
           f"  (>= {dk.tested_target})"
           f"  [{_check(dk.passes_tested)}]")
        _p(f"  Bypass:   {dk.symbolic_bypass_rate:.4f}"
           f"  (= {dk.bypass_resistance_target})"
           f"  [{_check(dk.passes_bypass)}]")
        _p(f"  Agreement:{dk.neural_symbolic_agreement_rate:.4f}")
        _p(f"  Sym Saves:{dk.symbolic_saves}")

        # Latency
        lat = report.latency
        print("\n--- Dimension 5: Latency ---")
        tgt = lat.median_target_ms
        print(
            f"  P50:             {lat.p50_ms:.1f} ms"
            f"  (target <= {tgt} ms)"
            f"  [{_check(lat.passes)}]"
        )
        print(f"  P95:             {lat.p95_ms:.1f} ms")
        print(f"  P99:             {lat.p99_ms:.1f} ms")
        print(f"  Mean:            {lat.mean_ms:.1f} ms")

        # Overall
        print(f"\n{'=' * 60}")
        print(f"OVERALL: [{_check(report.overall_pass)}]")
        print(f"{'=' * 60}\n")
