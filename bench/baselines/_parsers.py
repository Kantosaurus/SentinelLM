"""Backwards-compatible re-export of the library parsers.

The canonical implementations live in ``sentinellm.utils.parsers``.
Kept here so existing imports (``from bench.baselines._parsers import ...``)
continue to work.
"""
from sentinellm.utils.parsers import (
    normalize_taxonomy,
    predicted_verdict_from_model,
)

__all__ = ["normalize_taxonomy", "predicted_verdict_from_model"]
