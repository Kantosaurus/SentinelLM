"""Core data models for SentinelLM. All models are frozen (immutable)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, model_validator

from sentinellm.core.enums import AnalysisTier, InputSurface, TrustLevel, Verdict


class AnalysisRequest(BaseModel):
    """An input to be analyzed by the pipeline."""

    model_config = {"frozen": True}

    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    surface: InputSurface
    trust_level: TrustLevel
    conversation_id: str
    turn_number: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class LexicalFlag(BaseModel):
    """A flag raised by the lexical analysis layer."""

    model_config = {"frozen": True}

    pattern_id: str
    matched_text: str
    taxonomy_id: str
    description: str
    is_veto: bool
    severity: float = Field(ge=0.0, le=1.0)


class LayerResult(BaseModel):
    """Result from a single analysis layer."""

    model_config = {"frozen": True}

    layer_name: str
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    flags: list[LexicalFlag] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    analysis_time_ms: float = 0.0
    details: str = ""


class SymbolicInput(BaseModel):
    """Structured predicates for symbolic verification. NEVER contains raw text."""

    model_config = {"frozen": True}

    has_veto_flags: bool
    veto_flag_ids: list[str] = Field(default_factory=list)
    instruction_in_non_prompt: bool
    source_surface: InputSurface
    source_trust_level: TrustLevel
    conversation_risk_score: float = 0.0
    request_rate_per_minute: float = 0.0
    encoding_density: float = 0.0
    neural_verdict: Verdict = Verdict.ALLOW
    neural_confidence: float = 0.0
    taxonomy_matches: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PipelineResult(BaseModel):
    """Final result from the full analysis pipeline."""

    model_config = {"frozen": True}

    request_id: str
    final_verdict: Verdict
    layer_results: list[LayerResult] = Field(default_factory=list)
    symbolic_verdict: Verdict = Verdict.ALLOW
    neural_verdict: Verdict = Verdict.ALLOW
    dual_key_agreement: bool = True
    risk_score: float = 0.0
    taxonomy_matches: list[str] = Field(default_factory=list)
    analysis_time_ms: float = 0.0
    short_circuited: bool = False
    symbolic_evaluations: list[Any] = Field(default_factory=list)
