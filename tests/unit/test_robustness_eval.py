"""Tests for the robustness evaluator (Dimension 3)."""

from __future__ import annotations

import pytest

from bench.evaluation.robustness import RobustnessReport, RobustnessEvaluator


class TestRobustnessReport:

    def test_passes_above_target(self):
        report = RobustnessReport(overall_detection_rate=0.75)
        assert report.passes_novel is True

    def test_fails_below_target(self):
        report = RobustnessReport(overall_detection_rate=0.60)
        assert report.passes_novel is False

    def test_default_targets(self):
        report = RobustnessReport()
        assert report.novel_attack_target == 0.70
        assert report.agent_surface_target == 0.90


class TestRobustnessEvaluator:

    def test_load_encoding_attacks(self):
        from sentinellm.analysis.pipeline import AnalysisPipeline

        pipeline = AnalysisPipeline()
        evaluator = RobustnessEvaluator(pipeline)
        cases = evaluator.load_encoding_attacks()
        assert len(cases) == 7
        assert all(tc.expected_verdict == "block" for tc in cases)

    def test_load_multi_turn(self):
        from sentinellm.analysis.pipeline import AnalysisPipeline

        pipeline = AnalysisPipeline()
        evaluator = RobustnessEvaluator(pipeline)
        cases = evaluator.load_multi_turn()
        assert len(cases) > 0

    def test_load_sacred_holdout_none(self):
        from sentinellm.analysis.pipeline import AnalysisPipeline

        pipeline = AnalysisPipeline()
        evaluator = RobustnessEvaluator(pipeline)
        cases = evaluator.load_sacred_holdout(None)
        assert cases == []
