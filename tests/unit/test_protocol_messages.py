"""Tests for ASP wire protocol message types."""
import json
from datetime import datetime, timezone

import pytest

from sentinellm.protocol.messages import (
    ASPMessageBase,
    IntentTrace,
    PolicyAction,
    Provenance,
    ThreatReport,
)


class TestIntentTrace:

    def test_intent_trace_creation(self):
        """IntentTrace should have correct defaults and accept fields."""
        msg = IntentTrace(
            turn_id="turn-001",
            inferred_goal="Ask about weather",
            confidence=0.85,
            reasoning_chain=["step1", "step2"],
        )
        assert msg.type == "intent_trace"
        assert msg.turn_id == "turn-001"
        assert msg.inferred_goal == "Ask about weather"
        assert msg.confidence == 0.85
        assert len(msg.reasoning_chain) == 2

    def test_intent_trace_defaults(self):
        msg = IntentTrace()
        assert msg.type == "intent_trace"
        assert msg.turn_id == ""
        assert msg.confidence == 0.0
        assert msg.reasoning_chain == []
        assert msg.trajectory == []
        assert msg.version == "1.0"
        assert msg.signature == ""


class TestThreatReport:

    def test_threat_report_creation(self):
        msg = ThreatReport(
            risk_score=0.85,
            symbolic_verdict="block",
            neural_verdict="block",
            dual_key_agreement=True,
            explanation="Injection detected",
        )
        assert msg.type == "threat_report"
        assert msg.risk_score == 0.85
        assert msg.symbolic_verdict == "block"
        assert msg.explanation == "Injection detected"

    def test_threat_report_defaults(self):
        msg = ThreatReport()
        assert msg.risk_score == 0.0
        assert msg.symbolic_verdict == "allow"
        assert msg.dual_key_agreement is True
        assert "lexical" in msg.evidence


class TestPolicyAction:

    def test_policy_action_creation(self):
        msg = PolicyAction(
            action="block",
            reason_code="INJ-001",
            enforced_by="symbolic_engine",
            explanation="Veto flag detected",
        )
        assert msg.type == "policy_action"
        assert msg.action == "block"
        assert msg.reason_code == "INJ-001"

    def test_policy_action_defaults(self):
        msg = PolicyAction()
        assert msg.action == "allow"
        assert msg.alternatives == []


class TestProvenance:

    def test_provenance_creation(self):
        msg = Provenance(
            analysis_time_ms=12.5,
            model_version="sentinellm-v0.1",
        )
        assert msg.type == "provenance"
        assert msg.analysis_time_ms == 12.5
        assert msg.model_version == "sentinellm-v0.1"


class TestSignableDict:

    def test_to_signable_dict_excludes_signature(self):
        """to_signable_dict must exclude the signature field."""
        msg = IntentTrace(
            turn_id="t1",
            inferred_goal="test",
            confidence=0.5,
        )
        # Manually set a signature via model_copy
        signed = msg.model_copy(update={"signature": "abc123"})
        assert signed.signature == "abc123"

        signable = signed.to_signable_dict()
        assert "signature" not in signable

    def test_to_signable_dict_preserves_other_fields(self):
        msg = IntentTrace(turn_id="t1", confidence=0.9)
        d = msg.to_signable_dict()
        assert d["turn_id"] == "t1"
        assert d["confidence"] == 0.9
        assert d["type"] == "intent_trace"


class TestMessageSerialization:

    def test_message_serialization_roundtrip(self):
        """Serialize to JSON and back should preserve data."""
        msg = ThreatReport(
            risk_score=0.75,
            symbolic_verdict="block",
            explanation="Test threat",
        )
        json_str = msg.model_dump_json()
        data = json.loads(json_str)
        assert data["risk_score"] == 0.75
        assert data["type"] == "threat_report"
        assert data["symbolic_verdict"] == "block"

    def test_message_defaults_have_timestamp(self):
        """All messages should have a timestamp by default."""
        msg = ASPMessageBase()
        assert msg.timestamp is not None
        assert msg.timestamp.tzinfo is not None or msg.timestamp.tzinfo == timezone.utc

    def test_all_message_types_have_version(self):
        for cls in [IntentTrace, ThreatReport, PolicyAction, Provenance]:
            msg = cls()
            assert msg.version == "1.0"
