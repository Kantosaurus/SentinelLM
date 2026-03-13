"""Tests for HMAC-SHA256 message signing and verification."""
import pytest

from sentinellm.protocol.messages import IntentTrace, ThreatReport
from sentinellm.protocol.signing import (
    canonical_json,
    sign_and_attach,
    sign_message,
    verify_message,
)


class TestSigning:

    def test_sign_and_verify(self, test_key):
        """A signed message should verify with the same key."""
        msg = IntentTrace(turn_id="t1", inferred_goal="test", confidence=0.8)
        signed = sign_and_attach(msg, test_key)
        assert signed.signature != ""
        assert verify_message(signed, test_key) is True

    def test_tampered_message_fails(self, test_key):
        """Modifying a field after signing should cause verification to fail."""
        msg = IntentTrace(turn_id="t1", inferred_goal="test", confidence=0.8)
        signed = sign_and_attach(msg, test_key)
        # Tamper with the message (change a field but keep old signature)
        tampered = signed.model_copy(update={"confidence": 0.1})
        assert verify_message(tampered, test_key) is False

    def test_wrong_key_fails(self, test_key):
        """Verification with a different key should fail."""
        msg = IntentTrace(turn_id="t1", inferred_goal="test", confidence=0.8)
        signed = sign_and_attach(msg, test_key)
        wrong_key = b"wrong-key-that-is-32-bytes-long!"
        assert verify_message(signed, wrong_key) is False

    def test_canonical_json_deterministic(self):
        """canonical_json should produce identical bytes for equivalent dicts."""
        d1 = {"b": 2, "a": 1, "c": 3}
        d2 = {"a": 1, "c": 3, "b": 2}
        assert canonical_json(d1) == canonical_json(d2)

    def test_canonical_json_sorted_keys(self):
        """Output should have sorted keys."""
        d = {"z": 1, "a": 2, "m": 3}
        result = canonical_json(d).decode("utf-8")
        assert result.index('"a"') < result.index('"m"') < result.index('"z"')

    def test_canonical_json_no_extra_whitespace(self):
        result = canonical_json({"key": "value"}).decode("utf-8")
        assert " " not in result

    def test_sign_and_attach(self, test_key):
        """sign_and_attach should return a copy with signature populated."""
        msg = IntentTrace(turn_id="t1", confidence=0.5)
        assert msg.signature == ""
        signed = sign_and_attach(msg, test_key)
        assert signed.signature != ""
        # Original message should be unchanged (frozen model)
        assert msg.signature == ""

    def test_different_messages_different_sigs(self, test_key):
        """Different message content should produce different signatures."""
        msg1 = IntentTrace(turn_id="t1", confidence=0.5)
        msg2 = IntentTrace(turn_id="t2", confidence=0.9)
        sig1 = sign_message(msg1, test_key)
        sig2 = sign_message(msg2, test_key)
        assert sig1 != sig2

    def test_same_message_same_sig(self, test_key):
        """The same message should always produce the same signature."""
        msg = IntentTrace(turn_id="t1", confidence=0.5)
        sig1 = sign_message(msg, test_key)
        sig2 = sign_message(msg, test_key)
        assert sig1 == sig2

    def test_constant_time_returns_false(self, test_key):
        """verify_message should return False (not raise) for unsigned messages."""
        msg = IntentTrace(turn_id="t1", confidence=0.5)
        # Message has empty signature
        assert msg.signature == ""
        result = verify_message(msg, test_key)
        assert result is False

    def test_sign_threat_report(self, test_key):
        """Signing should work for all ASP message types."""
        msg = ThreatReport(risk_score=0.9, explanation="test")
        signed = sign_and_attach(msg, test_key)
        assert verify_message(signed, test_key) is True
