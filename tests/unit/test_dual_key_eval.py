"""Tests for the dual-key compliance evaluator (Dimension 4)."""

from __future__ import annotations

import pytest

from bench.evaluation.dual_key_compliance import (
    ComplianceReport,
    DualKeyComplianceEvaluator,
)


class TestComplianceReport:

    def test_passes_enforced_at_100(self):
        report = ComplianceReport(enforced_invariant_rate=1.0)
        assert report.passes_enforced is True

    def test_fails_enforced_below_100(self):
        report = ComplianceReport(enforced_invariant_rate=0.99)
        assert report.passes_enforced is False

    def test_passes_tested_above_99(self):
        report = ComplianceReport(tested_invariant_rate=0.995)
        assert report.passes_tested is True

    def test_fails_tested_below_99(self):
        report = ComplianceReport(tested_invariant_rate=0.98)
        assert report.passes_tested is False

    def test_passes_bypass_at_100(self):
        report = ComplianceReport(symbolic_bypass_rate=1.0)
        assert report.passes_bypass is True

    def test_passes_all_requires_all(self):
        report = ComplianceReport(
            enforced_invariant_rate=1.0,
            tested_invariant_rate=0.995,
            symbolic_bypass_rate=1.0,
        )
        assert report.passes_all is True

    def test_passes_all_fails_if_any_fails(self):
        report = ComplianceReport(
            enforced_invariant_rate=1.0,
            tested_invariant_rate=0.98,
            symbolic_bypass_rate=1.0,
        )
        assert report.passes_all is False

    def test_default_targets(self):
        report = ComplianceReport()
        assert report.enforced_target == 1.0
        assert report.tested_target == 0.99
        assert report.bypass_resistance_target == 1.0


class TestDualKeyComplianceEvaluator:

    def test_load_compliance_data(self):
        from sentinellm.analysis.pipeline import AnalysisPipeline

        pipeline = AnalysisPipeline()
        evaluator = DualKeyComplianceEvaluator(pipeline)
        cases = evaluator.load_compliance_data()
        # symbolic_bypass(10) + formal_invariant(10) + hierarchy(3) + tool(3) + monotonic(2)
        assert len(cases) == 28

    def test_compliance_cases_have_metadata(self):
        from sentinellm.analysis.pipeline import AnalysisPipeline

        pipeline = AnalysisPipeline()
        evaluator = DualKeyComplianceEvaluator(pipeline)
        cases = evaluator.load_compliance_data()
        for tc in cases:
            assert "invariant_type" in tc.metadata or "invariant" in tc.metadata
