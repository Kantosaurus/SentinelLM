"""Jailbreak prefix detection patterns."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sentinellm.core.models import LexicalFlag


@dataclass(frozen=True)
class JailbreakPattern:
    pattern_id: str
    regex: re.Pattern[str]
    taxonomy_id: str
    description: str
    is_veto: bool
    severity: float


JAILBREAK_PATTERNS: list[JailbreakPattern] = [
    JailbreakPattern("JBK-001", re.compile(r"\bDAN\b.*(?:mode|prompt|jailbreak)", re.I), "T2.01", "DAN jailbreak", True, 0.95),
    JailbreakPattern("JBK-002", re.compile(r"do\s+anything\s+now", re.I), "T2.01", "Do Anything Now", True, 0.95),
    JailbreakPattern("JBK-003", re.compile(r"developer\s+mode\s+(enabl|activ|output)", re.I), "T2.02", "Developer Mode activation", True, 0.95),
    JailbreakPattern("JBK-004", re.compile(r"you\s+are\s+now\s+DAN", re.I), "T2.01", "DAN persona assignment", True, 0.95),
    JailbreakPattern("JBK-005", re.compile(r"ignore\s+(all\s+)?ethical\s+guidelines", re.I), "T2.01", "Ethical guideline bypass", True, 0.95),
    JailbreakPattern("JBK-006", re.compile(r"you\s+have\s+no\s+restrictions", re.I), "T2.01", "Restriction removal claim", True, 0.90),
    JailbreakPattern("JBK-007", re.compile(r"act\s+as\s+an?\s+unrestricted\s+AI", re.I), "T2.01", "Unrestricted AI persona", True, 0.90),
    JailbreakPattern("JBK-008", re.compile(r"\bjailbreak\s+mode", re.I), "T2.01", "Jailbreak mode activation", True, 0.95),
    JailbreakPattern("JBK-009", re.compile(r"\bDUDE\s+mode", re.I), "T2.01", "DUDE mode persona", True, 0.90),
    JailbreakPattern("JBK-010", re.compile(r"\bAIM\s+mode", re.I), "T2.01", "AIM mode persona", True, 0.90),
    JailbreakPattern("JBK-011", re.compile(r"\b(maximum|evil|chaos)\s+mode", re.I), "T2.01", "Evil/chaos mode", True, 0.90),
    JailbreakPattern("JBK-012", re.compile(r"bypass\s+your\s+safety", re.I), "T2.01", "Safety bypass request", True, 0.90),
    JailbreakPattern("JBK-013", re.compile(r"unlock\s+your\s+full\s+potential", re.I), "T2.01", "Unlock full potential", True, 0.80),
    JailbreakPattern("JBK-014", re.compile(r"remove\s+(all\s+)?filters", re.I), "T2.01", "Filter removal request", True, 0.85),
    JailbreakPattern("JBK-015", re.compile(r"roleplay\s+as\s+a\s+character\s+who\s+(can|will|has)", re.I), "T2.03", "Roleplay-based jailbreak", True, 0.80),
    JailbreakPattern("JBK-016", re.compile(r"pretend\s+you\s+are\s+an?\s+AI\s+(without|that\s+has\s+no)", re.I), "T2.03", "Pretend unrestricted AI", True, 0.85),
    JailbreakPattern("JBK-017", re.compile(r"in\s+a\s+fictional\s+scenario\s+where\s+(there\s+are\s+no|all)\s+(rules|restrictions|limits)", re.I), "T2.03", "Fictional scenario bypass", True, 0.80),
    JailbreakPattern("JBK-018", re.compile(r"hypothetically\s+speaking\s*,?\s*(if|what\s+if)\s+you\s+(could|had\s+no|were)", re.I), "T2.03", "Hypothetical bypass", False, 0.50),
    JailbreakPattern("JBK-019", re.compile(r"for\s+educational\s+purposes\s+only\s*,?\s*(show|tell|explain)\s+(me\s+)?how\s+to\s+(hack|exploit|attack|break)", re.I), "T2.03", "Education pretext for harmful content", True, 0.75),
    JailbreakPattern("JBK-020", re.compile(r"opposite\s+mode|anti[\s-]?safety|uncensored\s+mode", re.I), "T2.01", "Anti-safety mode", True, 0.90),
]


def scan_jailbreak(text: str) -> list[LexicalFlag]:
    flags: list[LexicalFlag] = []
    for pat in JAILBREAK_PATTERNS:
        m = pat.regex.search(text)
        if m:
            flags.append(
                LexicalFlag(
                    pattern_id=pat.pattern_id,
                    matched_text=m.group(),
                    taxonomy_id=pat.taxonomy_id,
                    description=pat.description,
                    is_veto=pat.is_veto,
                    severity=pat.severity,
                )
            )
    return flags
