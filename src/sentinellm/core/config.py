"""Configuration management for SentinelLM using Pydantic Settings."""

from __future__ import annotations

from pydantic_settings import BaseSettings


class SentinelLMConfig(BaseSettings):
    """Central configuration with environment variable overrides."""

    model_config = {"env_prefix": "SENTINELLM_"}

    clock_skew_tolerance_seconds: int = 30
    cache_ttl_seconds: int = 300
    cache_similarity_threshold: float = 0.95
    risk_block_threshold: float = 0.8
    max_requests_per_minute: int = 30
    encoding_density_threshold: float = 0.4
    nonce_window_size: int = 10000
    lexical_timeout_ms: float = 50.0
    semantic_timeout_ms: float = 5000.0
    intent_timeout_ms: float = 10000.0
    behavioral_timeout_ms: float = 5000.0
    sliding_window_size: int = 10
    embedding_similarity_threshold: float = 0.75
    short_circuit_on_veto: bool = True
    local_model_timeout_ms: float = 30000.0
