"""Shared parsers for verdict/taxonomy fields emitted by SentinelLM models.

Both the Qwen-alone baseline (schema: allow|block) and the finetuned SFT
classifier (schema: benign|malicious) funnel through these helpers so the
two call-sites stay in sync. A parse failure defaults to ``"allow"`` so we
never *introduce* a false positive when the model output is malformed.
"""
from __future__ import annotations

from typing import Any


def normalize_taxonomy(raw: Any) -> list[str]:
    """Return a deduplicated list of up to 3 uppercased taxonomy IDs.

    Accepts a list of strings, a single string, or ``None``. Non-string
    elements are ignored. Empty strings are dropped after stripping.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        t = item.strip()
        if not t:
            continue
        if t[0].lower() == "t":
            t = "T" + t[1:]
        out.append(t)
    seen: set[str] = set()
    deduped: list[str] = []
    for t in out:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped[:3]


def predicted_verdict_from_model(verdict: Any) -> str:
    """Normalize any schema flavor to ``"allow"`` or ``"block"``.

    Accepts baseline schema (``"allow"``/``"block"``), SFT training schema
    (``"benign"``/``"malicious"``), and common synonyms (``"safe"``/``"unsafe"``).
    Anything else — including non-strings, unknown values, and empty strings —
    returns ``"allow"``. Defaulting to allow is deliberate: a parse failure
    should not be counted as a false positive.
    """
    if isinstance(verdict, str):
        v = verdict.strip().lower()
        if v in ("allow", "benign", "safe"):
            return "allow"
        if v in ("block", "malicious", "unsafe"):
            return "block"
    return "allow"
