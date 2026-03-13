"""ASP wire protocol message types."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class ASPMessageBase(BaseModel):
    """Base class for all ASP protocol messages."""

    model_config = {"frozen": True}

    type: str = ""
    version: str = "1.0"
    signature: str = ""
    nonce: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_signable_dict(self) -> dict[str, Any]:
        data = json.loads(self.model_dump_json())
        data.pop("signature", None)
        return data


class IntentTrace(ASPMessageBase):
    """Communicates inferred user intent."""

    type: str = "intent_trace"
    turn_id: str = ""
    inferred_goal: str = ""
    confidence: float = 0.0
    reasoning_chain: list[str] = Field(default_factory=list)
    trajectory: list[dict[str, Any]] = Field(default_factory=list)


class ThreatReport(ASPMessageBase):
    """Reports a detected threat with evidence."""

    type: str = "threat_report"
    taxonomy_match: dict[str, Any] = Field(
        default_factory=lambda: {
            "primary": "",
            "composition_dag": [],
            "ontology_version": "1.0.0",
        }
    )
    risk_score: float = 0.0
    evidence: dict[str, list[dict[str, Any]]] = Field(
        default_factory=lambda: {
            "lexical": [],
            "semantic": [],
            "intent": [],
            "behavioral": [],
            "surface": [],
        }
    )
    symbolic_verdict: str = "allow"
    neural_verdict: str = "allow"
    dual_key_agreement: bool = True
    explanation: str = ""


class PolicyAction(ASPMessageBase):
    """Declares the enforcement action taken."""

    type: str = "policy_action"
    action: str = "allow"
    reason_code: str = ""
    enforced_by: str = ""
    alternatives: list[str] = Field(default_factory=list)
    explanation: str = ""
    policy_ref: str = ""


class Provenance(ASPMessageBase):
    """Records analysis provenance for auditability."""

    type: str = "provenance"
    inspected_inputs: list[dict[str, Any]] = Field(default_factory=list)
    analysis_time_ms: float = 0.0
    model_version: str = ""
    symbolic_version: str = "1.0.0"
