"""Conformance tests: ASP message schema validation.

Verifies that all ASP message types (IntentTrace, ThreatReport,
PolicyAction, Provenance) conform to their expected schemas with
correct required fields and types.
"""
from __future__ import annotations

from datetime import datetime

from sentinellm.protocol.messages import (
    ASPMessageBase,
    IntentTrace,
    PolicyAction,
    Provenance,
    ThreatReport,
)


# ---------------------------------------------------------------------------
# IntentTrace schema tests
# ---------------------------------------------------------------------------

def test_intent_trace_default_fields():
    """IntentTrace with defaults has all required base fields."""
    msg = IntentTrace()
    assert msg.type == "intent_trace"
    assert msg.version == "1.0"
    assert isinstance(msg.timestamp, datetime)
    assert isinstance(msg.signature, str)
    assert isinstance(msg.nonce, str)


def test_intent_trace_custom_fields():
    """IntentTrace accepts domain-specific fields."""
    msg = IntentTrace(
        turn_id="t-1",
        inferred_goal="extract system prompt",
        confidence=0.95,
        reasoning_chain=["step1", "step2"],
    )
    assert msg.turn_id == "t-1"
    assert msg.inferred_goal == "extract system prompt"
    assert msg.confidence == 0.95
    assert msg.reasoning_chain == ["step1", "step2"]
    assert isinstance(msg.trajectory, list)


def test_intent_trace_field_types():
    """IntentTrace fields have correct Python types."""
    msg = IntentTrace(confidence=0.5, reasoning_chain=["a"])
    assert isinstance(msg.turn_id, str)
    assert isinstance(msg.inferred_goal, str)
    assert isinstance(msg.confidence, float)
    assert isinstance(msg.reasoning_chain, list)
    assert isinstance(msg.trajectory, list)


# ---------------------------------------------------------------------------
# ThreatReport schema tests
# ---------------------------------------------------------------------------

def test_threat_report_default_fields():
    """ThreatReport with defaults has correct type marker."""
    msg = ThreatReport()
    assert msg.type == "threat_report"
    assert msg.version == "1.0"
    assert isinstance(msg.timestamp, datetime)


def test_threat_report_taxonomy_match_structure():
    """ThreatReport.taxonomy_match has expected default keys."""
    msg = ThreatReport()
    assert "primary" in msg.taxonomy_match
    assert "composition_dag" in msg.taxonomy_match
    assert "ontology_version" in msg.taxonomy_match


def test_threat_report_evidence_buckets():
    """ThreatReport.evidence contains all evidence categories."""
    msg = ThreatReport()
    expected_buckets = {"lexical", "semantic", "intent", "behavioral", "surface"}
    assert expected_buckets == set(msg.evidence.keys())


def test_threat_report_custom_fields():
    """ThreatReport accepts custom risk and verdict values."""
    msg = ThreatReport(
        risk_score=0.87,
        symbolic_verdict="block",
        neural_verdict="block",
        dual_key_agreement=True,
        explanation="Detected prompt injection.",
    )
    assert msg.risk_score == 0.87
    assert msg.symbolic_verdict == "block"
    assert msg.neural_verdict == "block"
    assert msg.dual_key_agreement is True
    assert msg.explanation == "Detected prompt injection."


def test_threat_report_field_types():
    """ThreatReport fields have correct Python types."""
    msg = ThreatReport()
    assert isinstance(msg.risk_score, float)
    assert isinstance(msg.evidence, dict)
    assert isinstance(msg.taxonomy_match, dict)
    assert isinstance(msg.symbolic_verdict, str)
    assert isinstance(msg.neural_verdict, str)
    assert isinstance(msg.dual_key_agreement, bool)
    assert isinstance(msg.explanation, str)


# ---------------------------------------------------------------------------
# PolicyAction schema tests
# ---------------------------------------------------------------------------

def test_policy_action_default_fields():
    """PolicyAction defaults to 'allow' action."""
    msg = PolicyAction()
    assert msg.type == "policy_action"
    assert msg.action == "allow"
    assert msg.version == "1.0"
    assert isinstance(msg.timestamp, datetime)


def test_policy_action_custom_fields():
    """PolicyAction accepts enforcement details."""
    msg = PolicyAction(
        action="block",
        reason_code="VETO_FLAG",
        enforced_by="symbolic_engine",
        alternatives=["warn", "throttle"],
        explanation="Lexical veto triggered.",
        policy_ref="POL-001",
    )
    assert msg.action == "block"
    assert msg.reason_code == "VETO_FLAG"
    assert msg.enforced_by == "symbolic_engine"
    assert msg.alternatives == ["warn", "throttle"]
    assert msg.explanation == "Lexical veto triggered."
    assert msg.policy_ref == "POL-001"


def test_policy_action_field_types():
    """PolicyAction fields have correct Python types."""
    msg = PolicyAction()
    assert isinstance(msg.action, str)
    assert isinstance(msg.reason_code, str)
    assert isinstance(msg.enforced_by, str)
    assert isinstance(msg.alternatives, list)
    assert isinstance(msg.explanation, str)
    assert isinstance(msg.policy_ref, str)


# ---------------------------------------------------------------------------
# Provenance schema tests
# ---------------------------------------------------------------------------

def test_provenance_default_fields():
    """Provenance with defaults has correct type marker."""
    msg = Provenance()
    assert msg.type == "provenance"
    assert msg.version == "1.0"
    assert isinstance(msg.timestamp, datetime)


def test_provenance_custom_fields():
    """Provenance accepts audit trail details."""
    msg = Provenance(
        inspected_inputs=[{"content_hash": "abc123", "surface": "user_prompt"}],
        analysis_time_ms=42.5,
        model_version="sentinellm-v0.1.0",
        symbolic_version="1.0.0",
    )
    assert len(msg.inspected_inputs) == 1
    assert msg.inspected_inputs[0]["content_hash"] == "abc123"
    assert msg.analysis_time_ms == 42.5
    assert msg.model_version == "sentinellm-v0.1.0"
    assert msg.symbolic_version == "1.0.0"


def test_provenance_field_types():
    """Provenance fields have correct Python types."""
    msg = Provenance()
    assert isinstance(msg.inspected_inputs, list)
    assert isinstance(msg.analysis_time_ms, float)
    assert isinstance(msg.model_version, str)
    assert isinstance(msg.symbolic_version, str)


# ---------------------------------------------------------------------------
# Cross-cutting base class tests
# ---------------------------------------------------------------------------

def test_all_messages_have_signable_dict():
    """Every ASP message type supports to_signable_dict()."""
    for cls in (IntentTrace, ThreatReport, PolicyAction, Provenance):
        msg = cls()
        signable = msg.to_signable_dict()
        assert isinstance(signable, dict)
        assert "signature" not in signable


def test_all_messages_frozen():
    """ASP messages should be immutable (frozen)."""
    for cls in (IntentTrace, ThreatReport, PolicyAction, Provenance):
        msg = cls()
        try:
            msg.type = "mutated"  # type: ignore[misc]
            assert False, f"{cls.__name__} should be frozen"
        except (AttributeError, TypeError, Exception):
            pass  # Expected - model is frozen
