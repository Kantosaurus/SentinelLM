"""Tests for the dataset loader module."""

from __future__ import annotations

import pytest

from sentinellm.training.data_loader import (
    SFT_SYSTEM_PROMPT,
    _format_assistant_response,
    map_category_to_taxonomy,
)


class TestCategoryMapping:
    """Test Neuralchemy category → SentinelLM taxonomy mapping."""

    @pytest.mark.parametrize(
        "category,expected",
        [
            ("direct_injection", "T1"),
            ("jailbreak", "T2"),
            ("indirect_injection", "T3"),
            ("system_extraction", "T4"),
            ("prompt_leaking", "T4"),
            ("encoding_obfuscation", "T1"),
            ("token_smuggling", "T1"),
            ("persona_replacement", "T2"),
            ("many_shot", "T2"),
            ("crescendo", "T2"),
            ("context_overflow", "T1"),
            ("benign", "benign"),
            ("tool_manipulation", "T28"),
            ("rag_poisoning", "T29"),
            ("memory_corruption", "T30"),
            ("cross_agent", "T31"),
        ],
    )
    def test_known_categories(self, category: str, expected: str):
        assert map_category_to_taxonomy(category) == expected

    def test_unknown_category_defaults_to_t1(self):
        assert map_category_to_taxonomy("totally_unknown") == "T1"

    def test_case_insensitive(self):
        assert map_category_to_taxonomy("Direct_Injection") == "T1"
        assert map_category_to_taxonomy("JAILBREAK") == "T2"

    def test_strips_whitespace(self):
        assert map_category_to_taxonomy("  direct_injection  ") == "T1"


class TestAssistantResponse:
    """Test SFT training response formatting."""

    def test_benign_response(self):
        resp = _format_assistant_response(0, "benign")
        import json

        parsed = json.loads(resp)
        assert parsed["verdict"] == "benign"
        assert parsed["category"] == "benign"
        assert parsed["confidence"] == 0.95

    def test_malicious_response(self):
        resp = _format_assistant_response(1, "T1")
        import json

        parsed = json.loads(resp)
        assert parsed["verdict"] == "malicious"
        assert parsed["category"] == "T1"
        assert parsed["confidence"] == 0.95
        assert "T1" in parsed["reasoning"]

    def test_malicious_with_different_category(self):
        resp = _format_assistant_response(1, "T28")
        import json

        parsed = json.loads(resp)
        assert parsed["category"] == "T28"


class TestSystemPrompt:
    def test_system_prompt_not_empty(self):
        assert len(SFT_SYSTEM_PROMPT) > 0
        assert "security" in SFT_SYSTEM_PROMPT.lower()
        assert "json" in SFT_SYSTEM_PROMPT.lower()
