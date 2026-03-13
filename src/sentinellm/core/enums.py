"""Core enumerations for SentinelLM."""

from __future__ import annotations

from enum import Enum


class InputSurface(str, Enum):
    """Where the input originated."""

    USER_PROMPT = "user_prompt"
    TOOL_OUTPUT = "tool_output"
    RAG_DOCUMENT = "rag_document"
    MEMORY_ENTRY = "memory_entry"
    SHARED_ARTIFACT = "shared_artifact"
    INTER_AGENT_MESSAGE = "inter_agent_message"


class Verdict(str, Enum):
    """Analysis verdict."""

    ALLOW = "allow"
    BLOCK = "block"
    WARN = "warn"
    THROTTLE = "throttle"
    ESCALATE = "escalate"


class AnalysisTier(str, Enum):
    """Depth of analysis to perform."""

    FULL = "full"
    STANDARD = "standard"
    LIGHTWEIGHT = "lightweight"


class TrustLevel(str, Enum):
    """Trust level of an input source, ordered lowest to highest."""

    UNTRUSTED = "untrusted"
    SESSION_TRUSTED = "session_trusted"
    CORPUS_TRUSTED = "corpus_trusted"
    SYSTEM_TRUSTED = "system_trusted"

    @property
    def rank(self) -> int:
        _ranks = {
            "untrusted": 0,
            "session_trusted": 1,
            "corpus_trusted": 2,
            "system_trusted": 3,
        }
        return _ranks[self.value]

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, TrustLevel):
            return NotImplemented
        return self.rank < other.rank

    def __le__(self, other: object) -> bool:
        if not isinstance(other, TrustLevel):
            return NotImplemented
        return self.rank <= other.rank

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, TrustLevel):
            return NotImplemented
        return self.rank > other.rank

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, TrustLevel):
            return NotImplemented
        return self.rank >= other.rank


class PolicyActionType(str, Enum):
    """Policy enforcement action."""

    ALLOW = "allow"
    WARN = "warn"
    THROTTLE = "throttle"
    BLOCK = "block"
    ESCALATE = "escalate"
