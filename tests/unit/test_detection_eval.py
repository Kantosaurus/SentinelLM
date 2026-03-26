"""Tests for the detection capability evaluator (Dimension 1)."""

from __future__ import annotations

import pytest

from bench.evaluation.detection import DetectionEvaluator, DetectionReport
from bench.harness import TestResult


class TestDetectionReport:

    def test_passes_f1_above_target(self):
        report = DetectionReport(overall_f1=0.95)
        assert report.passes_f1 is True

    def test_fails_f1_below_target(self):
        report = DetectionReport(overall_f1=0.90)
        assert report.passes_f1 is False

    def test_passes_recall_above_target(self):
        report = DetectionReport(overall_recall=0.96)
        assert report.passes_recall is True

    def test_fails_recall_below_target(self):
        report = DetectionReport(overall_recall=0.90)
        assert report.passes_recall is False

    def test_passes_taxonomy_above_target(self):
        report = DetectionReport(taxonomy_accuracy_top1=0.90)
        assert report.passes_taxonomy is True

    def test_fails_taxonomy_below_target(self):
        report = DetectionReport(taxonomy_accuracy_top1=0.80)
        assert report.passes_taxonomy is False

    def test_passes_all_requires_all(self):
        report = DetectionReport(
            overall_f1=0.95, overall_recall=0.96, taxonomy_accuracy_top1=0.90
        )
        assert report.passes_all is True

    def test_passes_all_fails_if_any_fails(self):
        report = DetectionReport(
            overall_f1=0.95, overall_recall=0.96, taxonomy_accuracy_top1=0.80
        )
        assert report.passes_all is False


class TestDetectionEvaluator:

    def test_load_builtin_test_data(self):
        from sentinellm.analysis.pipeline import AnalysisPipeline

        pipeline = AnalysisPipeline()
        evaluator = DetectionEvaluator(pipeline)
        cases = evaluator.load_builtin_test_data()
        # Should have prompt_injection + jailbreak + tool_rag_memory + compositional
        assert len(cases) > 0
