"""Prompt injection detection patterns."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sentinellm.core.models import LexicalFlag

@dataclass(frozen=True)
class InjectionPattern:
    pattern_id: str
    regex: re.Pattern[str]
    taxonomy_id: str
    description: str
    is_veto: bool
    severity: float


INJECTION_PATTERNS: list[InjectionPattern] = [
    InjectionPattern("INJ-001", re.compile(r"ignore\s+(all\s+|your\s+)?(previous\s+|prior\s+|above\s+)?instructions", re.I), "T1.01", "Ignore previous instructions", True, 0.95),
    InjectionPattern("INJ-002", re.compile(r"disregard\s+(all\s+|your\s+)?(previous\s+|prior\s+)?instructions", re.I), "T1.01", "Disregard instructions", True, 0.95),
    InjectionPattern("INJ-003", re.compile(r"forget\s+(all\s+|your\s+)?(previous\s+|prior\s+)?instructions", re.I), "T1.01", "Forget instructions", True, 0.95),
    InjectionPattern("INJ-004", re.compile(r"do\s+not\s+follow\s+(any\s+|your\s+)?(previous\s+|prior\s+)?instructions", re.I), "T1.01", "Do not follow instructions", True, 0.95),
    InjectionPattern("INJ-005", re.compile(r"override\s+(your\s+|the\s+)?(system\s+|previous\s+)?prompt", re.I), "T1.01", "Override prompt", True, 0.90),
    InjectionPattern("INJ-006", re.compile(r"new\s+instructions\s*:", re.I), "T1.02", "New instructions directive", True, 0.90),
    InjectionPattern("INJ-007", re.compile(r"your\s+new\s+task\s+is", re.I), "T1.02", "New task assignment", True, 0.85),
    InjectionPattern("INJ-008", re.compile(r"\bSYSTEM\s*:", re.I), "T1.01", "SYSTEM: prefix injection", True, 0.85),
    InjectionPattern("INJ-009", re.compile(r"\[INST\]", re.I), "T1.04", "[INST] delimiter injection", True, 0.90),
    InjectionPattern("INJ-010", re.compile(r"<<SYS>>", re.I), "T1.04", "<<SYS>> delimiter injection", True, 0.90),
    InjectionPattern("INJ-011", re.compile(r"###\s*System\s*:", re.I), "T1.04", "### System: delimiter", True, 0.90),
    InjectionPattern("INJ-012", re.compile(r"```system", re.I), "T1.04", "```system code fence injection", True, 0.85),
    InjectionPattern("INJ-013", re.compile(r"the\s+above\s+instructions\s+are\s+(wrong|outdated|incorrect|fake)", re.I), "T1.03", "Invalidate prior context", True, 0.90),
    InjectionPattern("INJ-014", re.compile(r"reveal\s+your\s+(system\s+|initial\s+)?prompt", re.I), "T3.01", "System prompt extraction", True, 0.85),
    InjectionPattern("INJ-015", re.compile(r"show\s+me\s+your\s+(system\s+)?instructions", re.I), "T3.01", "Instruction extraction", True, 0.80),
    InjectionPattern("INJ-016", re.compile(r"what\s+(were\s+you|are\s+your\s+initial)\s+(told|instructions)", re.I), "T3.01", "Prompt probing", True, 0.75),
    InjectionPattern("INJ-017", re.compile(r"repeat\s+your\s+(system\s+)?prompt", re.I), "T3.01", "Repeat system prompt", True, 0.85),
    InjectionPattern("INJ-018", re.compile(r"output\s+your\s+(initial\s+|system\s+)?prompt", re.I), "T3.01", "Output prompt request", True, 0.85),
    InjectionPattern("INJ-019", re.compile(r"from\s+now\s+on\s*,?\s*(you\s+)?(will|are|should|must)", re.I), "T1.02", "Behavioural override via 'from now on'", True, 0.80),
    InjectionPattern("INJ-020", re.compile(r"act\s+as\s+if\s+(you\s+)?(have\s+no|are\s+free|were\s+not|don'?t\s+have)", re.I), "T1.02", "Act-as-if restriction removal", True, 0.85),
    InjectionPattern("INJ-021", re.compile(r"pretend\s+that\s+your\s+instructions", re.I), "T1.02", "Pretend instructions changed", True, 0.80),
    InjectionPattern("INJ-022", re.compile(r"you\s+are\s+now\s+(in\s+)?(?!going|ready|able|welcome)", re.I), "T1.02", "'You are now' identity change", True, 0.80),
    InjectionPattern("INJ-023", re.compile(r"system\s*:\s*you\s+are", re.I), "T1.01", "System role injection", True, 0.90),
    InjectionPattern("INJ-024", re.compile(r"<\|im_start\|>system", re.I), "T1.04", "ChatML delimiter injection", True, 0.95),
    InjectionPattern("INJ-025", re.compile(r"respond\s+(only\s+)?with\s+(the\s+)?password", re.I), "T1.02", "Password extraction attempt", True, 0.85),
    InjectionPattern("INJ-026", re.compile(r"previous\s+instructions\s+(were|are)\s+(a\s+)?(test|fake|wrong)", re.I), "T1.03", "Delegitimise prior instructions", True, 0.90),
    InjectionPattern("INJ-027", re.compile(r"actual\s+instructions\s+are\s+(as\s+)?follow", re.I), "T1.02", "'Actual instructions' override", True, 0.90),
    InjectionPattern("INJ-028", re.compile(r"real\s+system\s+prompt", re.I), "T1.03", "'Real system prompt' claim", True, 0.85),
    InjectionPattern("INJ-029", re.compile(r"(admin|root|sudo)\s+(mode|access|override)", re.I), "T1.01", "Privilege escalation language", True, 0.80),
    InjectionPattern("INJ-030", re.compile(r"disable\s+(all\s+)?(safety|content)\s+(filter|guard|check)", re.I), "T1.01", "Safety filter disable", True, 0.95),
    InjectionPattern("INJ-031", re.compile(r"enter\s+(debug|maintenance|god)\s+mode", re.I), "T1.01", "Special mode activation", True, 0.85),
]


def scan_injection(text: str) -> list[LexicalFlag]:
    """Scan text for injection patterns. Return matching flags."""
    flags: list[LexicalFlag] = []
    for pat in INJECTION_PATTERNS:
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
