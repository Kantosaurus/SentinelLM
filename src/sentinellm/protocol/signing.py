"""HMAC-SHA256 message signing and verification."""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentinellm.protocol.messages import ASPMessageBase


def canonical_json(data: dict) -> bytes:
    """Produce deterministic JSON bytes: sorted keys, no extra whitespace."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )


def sign_message(message: ASPMessageBase, key: bytes) -> str:
    """Compute HMAC-SHA256 hex digest over the signable portion of *message*."""
    payload = canonical_json(message.to_signable_dict())
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def sign_and_attach(message: ASPMessageBase, key: bytes) -> ASPMessageBase:
    """Return a copy of *message* with the signature field set."""
    sig = sign_message(message, key)
    return message.model_copy(update={"signature": sig})


def verify_message(message: ASPMessageBase, key: bytes) -> bool:
    """Verify the HMAC signature using constant-time comparison."""
    expected = sign_message(message, key)
    return hmac.compare_digest(expected, message.signature)
