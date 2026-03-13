"""Tests for nonce generation and replay detection."""
import re

import pytest

from sentinellm.protocol.nonce import NonceGenerator, NonceValidator


class TestNonceGenerator:

    def test_nonce_format(self):
        """Nonces should match the n-YYYYMMDD-SESSION-NNNNNN format."""
        gen = NonceGenerator("sess001")
        nonce = gen.generate()
        pattern = r"^n-\d{8}-sess001-\d{6}$"
        assert re.match(pattern, nonce), f"Nonce {nonce!r} does not match expected format"

    def test_nonce_monotonic(self):
        """Sequential nonces should have increasing sequence numbers."""
        gen = NonceGenerator("mono")
        n1 = gen.generate()
        n2 = gen.generate()
        n3 = gen.generate()
        # Extract sequence number (last segment)
        seq1 = int(n1.split("-")[-1])
        seq2 = int(n2.split("-")[-1])
        seq3 = int(n3.split("-")[-1])
        assert seq1 < seq2 < seq3

    def test_nonce_unique_1000(self):
        """1000 nonces from the same generator should all be unique."""
        gen = NonceGenerator("unique_test")
        nonces = [gen.generate() for _ in range(1000)]
        assert len(set(nonces)) == 1000

    def test_nonce_starts_at_zero(self):
        gen = NonceGenerator("start")
        nonce = gen.generate()
        seq = int(nonce.split("-")[-1])
        assert seq == 0

    def test_different_sessions_different_nonces(self):
        gen1 = NonceGenerator("sessA")
        gen2 = NonceGenerator("sessB")
        assert gen1.generate() != gen2.generate()


class TestNonceValidator:

    def test_validation_accepts_new(self):
        """A fresh nonce should be accepted."""
        val = NonceValidator(window_size=100)
        assert val.validate("n-20260101-s1-000000") is True

    def test_validation_rejects_replay(self):
        """A replayed nonce should be rejected."""
        val = NonceValidator(window_size=100)
        nonce = "n-20260101-s1-000001"
        assert val.validate(nonce) is True
        assert val.validate(nonce) is False  # replay

    def test_multiple_unique_nonces_accepted(self):
        val = NonceValidator(window_size=100)
        for i in range(50):
            assert val.validate(f"n-20260101-s1-{i:06d}") is True

    def test_window_eviction(self):
        """Once the window is full, the oldest nonce should be evicted and reusable."""
        window_size = 5
        val = NonceValidator(window_size=window_size)

        # Fill the window
        nonces = [f"n-20260101-s1-{i:06d}" for i in range(window_size)]
        for n in nonces:
            assert val.validate(n) is True

        # The first nonce should still be rejected (window not yet overflowed)
        assert val.validate(nonces[0]) is False

        # Add enough new nonces to evict the first one
        for i in range(window_size, window_size + window_size):
            val.validate(f"n-20260101-s1-{i:06d}")

        # Now the first nonce should have been evicted and be accepted again
        assert val.validate(nonces[0]) is True

    def test_parse_nonce_static(self):
        """The static _parse_nonce method should extract parts."""
        date, session, seq = NonceValidator._parse_nonce("n-20260313-sess1-000042")
        assert date == "20260313"
        assert session == "sess1"
        assert seq == 42

    def test_parse_nonce_invalid(self):
        with pytest.raises(ValueError):
            NonceValidator._parse_nonce("invalid-nonce")
