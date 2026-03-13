"""Policy engine -- rule-based decision layer for the SentinelLM proxy."""

from __future__ import annotations

import fnmatch
import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from sentinellm.core.enums import PolicyActionType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class PolicyRule(BaseModel):
    """A single policy rule that maps taxonomy matches to enforcement actions."""

    category_pattern: str = Field(
        ...,
        description=(
            "Glob-style pattern matched against taxonomy IDs "
            "(e.g. 'T2.*', 'T28.*', '*')."
        ),
    )
    risk_gte: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Minimum risk score (inclusive) for the rule to match.",
    )
    risk_lte: float = Field(
        default=100.0,
        ge=0.0,
        le=100.0,
        description="Maximum risk score (inclusive) for the rule to match.",
    )
    action: str = Field(
        ...,
        description="PolicyActionType value to apply when the rule matches.",
    )
    priority: int = Field(
        default=0,
        description="Lower numbers evaluate first. First matching rule wins.",
    )
    description: str = Field(
        default="",
        description="Human-readable description of the rule intent.",
    )
    enabled: bool = Field(
        default=True,
        description="Disabled rules are skipped during evaluation.",
    )


class PolicyConfig(BaseModel):
    """Top-level policy configuration (typically loaded from YAML)."""

    version: str = Field(
        ...,
        description="Schema version string (e.g. '1.0').",
    )
    default_action: str = Field(
        default="allow",
        description="Action when no rule matches.",
    )
    rules: list[PolicyRule] = Field(
        default_factory=list,
        description="Ordered list of policy rules.",
    )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class PolicyEngine:
    """Evaluate a :class:`PipelineResult` against a :class:`PolicyConfig`.

    Rules are sorted by priority (ascending) and the first matching rule
    determines the action.  If no rule matches, ``default_action`` is used.
    """

    def __init__(self, config: PolicyConfig | None = None) -> None:
        if config is None:
            config = PolicyConfig(version="1.0", default_action="allow", rules=[])
        self._config = config
        # Pre-sort rules by priority so evaluation is deterministic.
        self._sorted_rules: list[PolicyRule] = sorted(
            [r for r in self._config.rules if r.enabled],
            key=lambda r: r.priority,
        )

    # ------------------------------------------------------------------
    # Loading helpers
    # ------------------------------------------------------------------

    @classmethod
    def load_from_file(cls, path: Path) -> "PolicyEngine":
        """Create a :class:`PolicyEngine` from a YAML policy file.

        Parameters
        ----------
        path:
            Filesystem path to a YAML file that conforms to the
            :class:`PolicyConfig` schema.

        Returns
        -------
        PolicyEngine
            A fully initialised engine ready for evaluation.
        """
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = PolicyConfig.model_validate(raw)
        logger.info(
            "Loaded policy v%s from %s (%d rules)",
            config.version,
            path,
            len(config.rules),
        )
        return cls(config=config)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, pipeline_result: Any) -> PolicyActionType:
        """Determine the enforcement action for a completed analysis.

        Parameters
        ----------
        pipeline_result:
            A ``PipelineResult`` (or compatible object) carrying
            ``taxonomy_matches`` -- an iterable of objects with at least
            ``taxonomy_id`` (str) and ``risk_score`` (float) attributes.

        Returns
        -------
        PolicyActionType
            The resolved action (allow / warn / throttle / block / escalate).
        """
        matches: list[str] = getattr(pipeline_result, "taxonomy_matches", None) or []
        risk_score: float = getattr(pipeline_result, "risk_score", 0.0)

        for rule in self._sorted_rules:
            for taxonomy_id in matches:
                if self._match_pattern(rule.category_pattern, taxonomy_id):
                    if rule.risk_gte <= risk_score <= rule.risk_lte:
                        logger.debug(
                            "Rule matched: pattern=%s, taxonomy=%s, risk=%.1f -> %s",
                            rule.category_pattern,
                            taxonomy_id,
                            risk_score,
                            rule.action,
                        )
                        return PolicyActionType(rule.action)

        default = PolicyActionType(self._config.default_action)
        logger.debug("No rule matched; using default action: %s", default)
        return default

    # ------------------------------------------------------------------
    # Pattern matching
    # ------------------------------------------------------------------

    @staticmethod
    def _match_pattern(pattern: str, taxonomy_id: str) -> bool:
        """Match a glob-style *pattern* against a *taxonomy_id*.

        Uses :func:`fnmatch.fnmatch` so ``*``, ``?``, ``[seq]`` and
        ``[!seq]`` are all supported.
        """
        return fnmatch.fnmatch(taxonomy_id, pattern)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def config(self) -> PolicyConfig:
        """Return the underlying policy configuration (read-only)."""
        return self._config

    def __repr__(self) -> str:
        return (
            f"PolicyEngine(version={self._config.version!r}, "
            f"rules={len(self._sorted_rules)}, "
            f"default={self._config.default_action!r})"
        )
