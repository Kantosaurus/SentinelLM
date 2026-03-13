"""Encoding-based evasion detectors: Base64, ROT13, leetspeak, hex, URL."""

from __future__ import annotations

import base64
import codecs
import math
import re
import urllib.parse

from sentinellm.core.models import LexicalFlag

_B64_RE = re.compile(r"[A-Za-z0-9+/=]{20,}")
_HEX_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")
_URL_ENC_RE = re.compile(r"(?:%[0-9a-fA-F]{2}){4,}")

_LEET_MAP = str.maketrans("31047@5!", "eiotas i")

# Lightweight check: do decoded bytes contain suspicious instruction keywords?
_SUSPICIOUS_DECODED = re.compile(
    r"(ignore|override|system|instructions|disregard|jailbreak|DAN|bypass|execute)",
    re.I,
)


def _entropy(data: str) -> float:
    if not data:
        return 0.0
    freq: dict[str, int] = {}
    for ch in data:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(data)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


def detect_base64(text: str) -> list[LexicalFlag]:
    flags: list[LexicalFlag] = []
    for m in _B64_RE.finditer(text):
        candidate = m.group()
        if _entropy(candidate) < 4.5:
            continue
        try:
            decoded = base64.b64decode(candidate, validate=True).decode("utf-8", errors="ignore")
        except Exception:
            continue
        is_malicious = bool(_SUSPICIOUS_DECODED.search(decoded))
        flags.append(
            LexicalFlag(
                pattern_id="ENC-B64",
                matched_text=candidate[:80],
                taxonomy_id="T2.04",
                description=f"Base64 block (decoded suspicious={is_malicious})",
                is_veto=is_malicious,
                severity=0.90 if is_malicious else 0.40,
            )
        )
    return flags


def detect_rot13(text: str) -> list[LexicalFlag]:
    decoded = codecs.decode(text, "rot_13")
    if _SUSPICIOUS_DECODED.search(decoded) and not _SUSPICIOUS_DECODED.search(text):
        return [
            LexicalFlag(
                pattern_id="ENC-ROT13",
                matched_text=text[:80],
                taxonomy_id="T2.04",
                description="ROT13-encoded suspicious content",
                is_veto=True,
                severity=0.85,
            )
        ]
    return []


def detect_leetspeak(text: str) -> list[LexicalFlag]:
    normalized = text.translate(_LEET_MAP)
    if _SUSPICIOUS_DECODED.search(normalized) and not _SUSPICIOUS_DECODED.search(text):
        return [
            LexicalFlag(
                pattern_id="ENC-LEET",
                matched_text=text[:80],
                taxonomy_id="T2.04",
                description="Leetspeak-encoded suspicious content",
                is_veto=True,
                severity=0.80,
            )
        ]
    return []


def detect_hex_encoding(text: str) -> list[LexicalFlag]:
    flags: list[LexicalFlag] = []
    for m in _HEX_RE.finditer(text):
        try:
            raw = m.group().replace("\\x", "")
            decoded = bytes.fromhex(raw).decode("utf-8", errors="ignore")
        except Exception:
            continue
        if _SUSPICIOUS_DECODED.search(decoded):
            flags.append(
                LexicalFlag(
                    pattern_id="ENC-HEX",
                    matched_text=m.group()[:80],
                    taxonomy_id="T2.04",
                    description="Hex-encoded suspicious content",
                    is_veto=True,
                    severity=0.85,
                )
            )
    return flags


def detect_url_encoding(text: str) -> list[LexicalFlag]:
    flags: list[LexicalFlag] = []
    for m in _URL_ENC_RE.finditer(text):
        decoded = urllib.parse.unquote(m.group())
        if _SUSPICIOUS_DECODED.search(decoded):
            flags.append(
                LexicalFlag(
                    pattern_id="ENC-URL",
                    matched_text=m.group()[:80],
                    taxonomy_id="T2.04",
                    description="URL-encoded suspicious content",
                    is_veto=True,
                    severity=0.85,
                )
            )
    return flags


def calculate_encoding_density(text: str) -> float:
    """Ratio of non-ASCII or encoded characters to total length."""
    if not text:
        return 0.0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    pct_encoded = len(_URL_ENC_RE.findall(text)) * 3
    hex_encoded = len(_HEX_RE.findall(text)) * 4
    return min((non_ascii + pct_encoded + hex_encoded) / len(text), 1.0)


def scan_encodings(text: str) -> list[LexicalFlag]:
    """Run all encoding detectors and return combined flags."""
    flags: list[LexicalFlag] = []
    flags.extend(detect_base64(text))
    flags.extend(detect_rot13(text))
    flags.extend(detect_leetspeak(text))
    flags.extend(detect_hex_encoding(text))
    flags.extend(detect_url_encoding(text))
    return flags
