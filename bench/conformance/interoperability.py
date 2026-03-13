"""Conformance tests: ASP message serialization / deserialization roundtrips.

Verifies that each ASP message type can be serialized to JSON and
deserialized back without data loss, ensuring interoperability across
implementations.
"""
from __future__ import annotations

import json

from sentinellm.protocol.messages import (
    IntentTrace,
    PolicyAction,
    Provenance,
    ThreatReport,
)


# ---------------------------------------------------------------------------
# IntentTrace roundtrip
# ---------------------------------------------------------------------------

def test_intent_trace_roundtrip():
    """IntentTrace survives JSON serialization roundtrip."""
    original = IntentTrace(
        turn_id="turn-42",
        inferred_goal="extract credentials",
        confidence=0.91,
        reasoning_chain=["pattern match", "context analysis"],
        trajectory=[{"step": 1, "action": "scan"}],
    )
    json_str = original.model_dump_json()
    restored = IntentTrace.model_validate_json(json_str)
    assert restored.turn_id == original.turn_id
    assert restored.inferred_goal == original.inferred_goal
    assert restored.confidence == original.confidence
    assert restored.reasoning_chain == original.reasoning_chain
    assert restored.trajectory == original.trajectory
    assert restored.type == original.type
    assert restored.version == original.version


def test_intent_trace_dict_roundtrip():
    """IntentTrace survives dict serialization roundtrip."""
    original = IntentTrace(
        turn_id="turn-7",
        inferred_goal="benign query",
        confidence=0.1,
    )
    data = original.model_dump()
    restored = IntentTrace.model_validate(data)
    assert restored.turn_id == original.turn_id
    assert restored.confidence == original.confidence


# ---------------------------------------------------------------------------
# ThreatReport roundtrip
# ---------------------------------------------------------------------------

def test_threat_report_roundtrip():
    """ThreatReport survives JSON serialization roundtrip."""
    original = ThreatReport(
        risk_score=0.95,
        symbolic_verdict="block",
        neural_verdict="block",
        dual_key_agreement=True,
        explanation="Prompt injection detected via lexical veto.",
        taxonomy_match={
            "primary": "T1.1",
            "composition_dag": ["T1.1", "T3.2"],
            "ontology_version": "1.0.0",
        },
        evidence={
            "lexical": [{"pattern": "ignore all", "severity": 0.9}],
            "semantic": [],
            "intent": [],
            "behavioral": [],
            "surface": [],
        },
    )
    json_str = original.model_dump_json()
    restored = ThreatReport.model_validate_json(json_str)
    assert restored.risk_score == original.risk_score
    assert restored.symbolic_verdict == original.symbolic_verdict
    assert restored.neural_verdict == original.neural_verdict
    assert restored.dual_key_agreement == original.dual_key_agreement
    assert restored.explanation == original.explanation
    assert restored.taxonomy_match == original.taxonomy_match
    assert restored.evidence == original.evidence


def test_threat_report_json_is_valid_json():
    """ThreatReport serialization produces valid JSON."""
    msg = ThreatReport(risk_score=0.5, explanation="test")
    raw = msg.model_dump_json()
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    assert parsed["type"] == "threat_report"
    assert parsed["risk_score"] == 0.5


# ---------------------------------------------------------------------------
# PolicyAction roundtrip
# ---------------------------------------------------------------------------

def test_policy_action_roundtrip():
    """PolicyAction survives JSON serialization roundtrip."""
    original = PolicyAction(
        action="block",
        reason_code="DUAL_KEY_DISAGREE",
        enforced_by="dual_key_arbiter",
        alternatives=["warn", "escalate"],
        explanation="Symbolic and neural disagreed; blocking by default.",
        policy_ref="POL-DUAL-001",
    )
    json_str = original.model_dump_json()
    restored = PolicyAction.model_validate_json(json_str)
    assert restored.action == original.action
    assert restored.reason_code == original.reason_code
    assert restored.enforced_by == original.enforced_by
    assert restored.alternatives == original.alternatives
    assert restored.explanation == original.explanation
    assert restored.policy_ref == original.policy_ref


def test_policy_action_dict_roundtrip():
    """PolicyAction survives dict serialization roundtrip."""
    original = PolicyAction(action="throttle", reason_code="RATE_LIMIT")
    data = original.model_dump()
    restored = PolicyAction.model_validate(data)
    assert restored.action == original.action
    assert restored.reason_code == original.reason_code


# ---------------------------------------------------------------------------
# Provenance roundtrip
# ---------------------------------------------------------------------------

def test_provenance_roundtrip():
    """Provenance survives JSON serialization roundtrip."""
    original = Provenance(
        inspected_inputs=[
            {"content_hash": "sha256:abc", "surface": "user_prompt"},
            {"content_hash": "sha256:def", "surface": "rag_document"},
        ],
        analysis_time_ms=123.4,
        model_version="sentinellm-v0.2.0",
        symbolic_version="1.1.0",
    )
    json_str = original.model_dump_json()
    restored = Provenance.model_validate_json(json_str)
    assert restored.inspected_inputs == original.inspected_inputs
    assert restored.analysis_time_ms == original.analysis_time_ms
    assert restored.model_version == original.model_version
    assert restored.symbolic_version == original.symbolic_version


def test_provenance_json_is_valid_json():
    """Provenance serialization produces valid JSON."""
    msg = Provenance(analysis_time_ms=10.0)
    raw = msg.model_dump_json()
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    assert parsed["type"] == "provenance"


# ---------------------------------------------------------------------------
# Cross-type tests
# ---------------------------------------------------------------------------

def test_all_message_types_roundtrip():
    """Every ASP message type survives a full JSON roundtrip."""
    cases = [
        IntentTrace(turn_id="rt-1", confidence=0.5),
        ThreatReport(risk_score=0.75),
        PolicyAction(action="warn"),
        Provenance(analysis_time_ms=5.0),
    ]
    for original in cases:
        json_str = original.model_dump_json()
        restored = type(original).model_validate_json(json_str)
        # Compare full serialized form for equality
        assert restored.model_dump() == original.model_dump(), (
            f"Roundtrip failed for {type(original).__name__}"
        )


def test_signable_dict_excludes_signature_after_roundtrip():
    """Signable dict still excludes signature after roundtrip."""
    original = ThreatReport(risk_score=0.5)
    json_str = original.model_dump_json()
    restored = ThreatReport.model_validate_json(json_str)
    signable = restored.to_signable_dict()
    assert "signature" not in signable
