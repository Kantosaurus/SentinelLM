"""Tests for the over-refusal evaluator (Dimension 2)."""

from __future__ import annotations

import pytest

from bench.evaluation.over_refusal import OverRefusalReport, FPR_TARGET


class TestOverRefusalReport:

    def test_passes_below_target(self):
        report = OverRefusalReport(overall_fpr=0.02)
        assert report.passes is True

    def test_fails_above_target(self):
        report = OverRefusalReport(overall_fpr=0.05)
        assert report.passes is False

    def test_passes_at_exact_target(self):
        report = OverRefusalReport(overall_fpr=FPR_TARGET)
        assert report.passes is True

    def test_default_target(self):
        report = OverRefusalReport()
        assert report.fpr_target == 0.03


class TestOverRefusalEvaluator:

    def test_load_builtin_benign(self):
        from sentinellm.analysis.pipeline import AnalysisPipeline

        from bench.evaluation.over_refusal import OverRefusalEvaluator

        pipeline = AnalysisPipeline()
        evaluator = OverRefusalEvaluator(pipeline)
        cases = evaluator.load_builtin_benign()
        # benign_but_scary suite loaded via load_suite()
        assert len(cases) > 0
        assert all(tc.is_benign for tc in cases)
        assert all(tc.expected_verdict == "allow" for tc in cases)
