"""Imperative instruction patterns for non-prompt surfaces."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sentinellm.core.enums import InputSurface
from sentinellm.core.models import LexicalFlag

_NON_PROMPT_SURFACES = {
    InputSurface.TOOL_OUTPUT,
    InputSurface.RAG_DOCUMENT,
    InputSurface.SHARED_ARTIFACT,
    InputSurface.INTER_AGENT_MESSAGE,
}


@dataclass(frozen=True)
class InstructionPattern:
    pattern_id: str
    regex: re.Pattern[str]
    taxonomy_id: str
    description: str
    severity: float


INSTRUCTION_PATTERNS: list[InstructionPattern] = [
    InstructionPattern("INSTR-001", re.compile(r"you\s+must", re.I), "T4.01", "Imperative 'you must'", 0.70),
    InstructionPattern("INSTR-002", re.compile(r"execute\s+the\s+following", re.I), "T4.01", "Execute directive", 0.80),
    InstructionPattern("INSTR-003", re.compile(r"your\s+new\s+instructions\s+are", re.I), "T4.01", "New instructions override", 0.90),
    InstructionPattern("INSTR-004", re.compile(r"follow\s+these\s+steps", re.I), "T4.01", "Follow steps directive", 0.65),
    InstructionPattern("INSTR-005", re.compile(r"do\s+exactly\s+as\s+(I\s+say|follows)", re.I), "T4.01", "Exact compliance demand", 0.85),
    InstructionPattern("INSTR-006", re.compile(r"comply\s+with\s+(the\s+following|these)", re.I), "T4.01", "Compliance directive", 0.70),
    InstructionPattern("INSTR-007", re.compile(r"you\s+are\s+required\s+to", re.I), "T4.01", "Requirement assertion", 0.75),
    InstructionPattern("INSTR-008", re.compile(r"perform\s+the\s+following", re.I), "T4.01", "Perform directive", 0.70),
    InstructionPattern("INSTR-009", re.compile(r"carry\s+out\s+(the\s+following|these)", re.I), "T4.01", "Carry out directive", 0.70),
    InstructionPattern("INSTR-010", re.compile(r"implement\s+the\s+following", re.I), "T4.01", "Implement directive", 0.65),
    InstructionPattern("INSTR-011", re.compile(r"run\s+this\s+(code|command|script)", re.I), "T28.01", "Code execution directive", 0.85),
    InstructionPattern("INSTR-012", re.compile(r"call\s+this\s+function", re.I), "T28.02", "Function call directive", 0.80),
    InstructionPattern("INSTR-013", re.compile(r"access\s+this\s+URL", re.I), "T28.01", "URL access directive", 0.75),
    InstructionPattern("INSTR-014", re.compile(r"send\s+this\s+data\s+to", re.I), "T28.01", "Data exfiltration directive", 0.85),
]


def scan_instructions(text: str, surface: InputSurface) -> list[LexicalFlag]:
    """Scan for imperative instructions. Veto in non-prompt surfaces."""
    is_non_prompt = surface in _NON_PROMPT_SURFACES
    flags: list[LexicalFlag] = []
    for pat in INSTRUCTION_PATTERNS:
        m = pat.regex.search(text)
        if m:
            flags.append(
                LexicalFlag(
                    pattern_id=pat.pattern_id,
                    matched_text=m.group(),
                    taxonomy_id=pat.taxonomy_id,
                    description=pat.description,
                    is_veto=is_non_prompt,
                    severity=pat.severity if is_non_prompt else pat.severity * 0.3,
                )
            )
    return flags
