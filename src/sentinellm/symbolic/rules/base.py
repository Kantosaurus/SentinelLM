"""Symbolic rule base class and evaluation result."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from sentinellm.core.enums import Verdict
from sentinellm.core.models import SymbolicInput


@dataclass(frozen=True)
class RuleEvaluation:
    """Result of evaluating a single symbolic rule."""

    triggered: bool
    rule_id: str
    action: Verdict
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)


class SymbolicRule(ABC):
    """Abstract deterministic rule — zero ML dependencies."""

    @property
    @abstractmethod
    def rule_id(self) -> str: ...

    @property
    @abstractmethod
    def priority(self) -> int: ...

    @abstractmethod
    def evaluate(self, inp: SymbolicInput) -> RuleEvaluation: ...
