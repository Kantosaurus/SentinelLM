"""Full ASP message validation: schema + signature + nonce + timestamp."""

from __future__ import annotations

from datetime import datetime, timezone

from sentinellm.protocol.errors import (
    ClockSkewExceeded,
    InvalidSignature,
    ReplayDetected,
)
from sentinellm.protocol.keys import KeyStore
from sentinellm.protocol.nonce import NonceValidator
from sentinellm.protocol.signing import verify_message


class MessageValidator:
    """Stateful validator holding a nonce window and key store."""

    def __init__(
        self,
        key_store: KeyStore,
        nonce_validator: NonceValidator | None = None,
        clock_skew_tolerance: int = 30,
    ) -> None:
        self._key_store = key_store
        self._nonce_validator = nonce_validator or NonceValidator()
        self._clock_skew_tolerance = clock_skew_tolerance

    def validate(self, message: object) -> bool:
        """Validate signature, nonce, and timestamp. Raises on failure."""
        from sentinellm.protocol.messages import ASPMessageBase

        if not isinstance(message, ASPMessageBase):
            raise TypeError("Expected an ASPMessageBase instance")

        _, key = self._key_store.get_current_key()

        # 1. Signature
        if not verify_message(message, key):
            raise InvalidSignature()

        # 2. Nonce replay
        if message.nonce and not self._nonce_validator.validate(message.nonce):
            raise ReplayDetected(message.nonce)

        # 3. Clock skew
        now = datetime.now(timezone.utc)
        msg_ts = message.timestamp
        if msg_ts.tzinfo is None:
            msg_ts = msg_ts.replace(tzinfo=timezone.utc)
        skew = abs((now - msg_ts).total_seconds())
        if skew > self._clock_skew_tolerance:
            raise ClockSkewExceeded(skew, self._clock_skew_tolerance)

        return True
