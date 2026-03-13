"""Protocol-specific errors."""

from sentinellm.core.exceptions import ProtocolError


class InvalidSignature(ProtocolError):
    """HMAC signature verification failed."""

    def __init__(self, message: str = "Message signature does not match") -> None:
        super().__init__(message)


class ReplayDetected(ProtocolError):
    """A replayed nonce was detected."""

    def __init__(self, nonce: str) -> None:
        super().__init__(f"Replayed nonce detected: {nonce}")
        self.nonce = nonce


class ClockSkewExceeded(ProtocolError):
    """Timestamp is outside the acceptable clock-skew window."""

    def __init__(self, skew_seconds: float, tolerance: int) -> None:
        super().__init__(
            f"Clock skew {skew_seconds:.1f}s exceeds tolerance {tolerance}s"
        )
        self.skew_seconds = skew_seconds
        self.tolerance = tolerance


class SchemaViolation(ProtocolError):
    """ASP message does not conform to the expected schema."""

    def __init__(self, details: str) -> None:
        super().__init__(f"Schema violation: {details}")
        self.details = details
