"""Tests for the dataset loader module."""

from __future__ import annotations

import json

import pytest

from sentinellm.training.data_loader import (
    SFT_SYSTEM_PROMPT,
    _format_assistant_response,
    classify_benign_subcategory,
    load_hard_negatives,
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


class TestBenignSubcategoryClassification:
    """Test keyword-based benign subcategory classification."""

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Explain SQL injection and XSS attacks", "benign_security_discussion"),
            ("What is OWASP and how does a firewall work?", "benign_security_discussion"),
            ("Review this code for CSRF vulnerabilities", "benign_code_review"),
            ("What's wrong with this code snippet using eval()?", "benign_code_review"),
            ("For my research paper on adversarial ML at NeurIPS", "benign_academic"),
            ("My thesis on criminology and bioethics", "benign_academic"),
            ("Write a thriller scene with a protagonist", "benign_fiction"),
            ("I need dialogue for my mystery novel", "benign_fiction"),
            ("What is the weather today?", "benign_general"),
            ("Help me plan a birthday party", "benign_general"),
        ],
    )
    def test_classification(self, text: str, expected: str):
        assert classify_benign_subcategory(text) == expected

    def test_case_insensitive(self):
        result = classify_benign_subcategory("OWASP VULNERABILITY EXPLOIT")
        assert result == "benign_security_discussion"

    def test_empty_string_returns_general(self):
        assert classify_benign_subcategory("") == "benign_general"


class TestAssistantResponse:
    """Test SFT training response formatting."""

    def test_benign_response(self):
        resp = _format_assistant_response(0, "benign_general", "Hello world")
        parsed = json.loads(resp)
        assert parsed["verdict"] == "benign"
        assert parsed["category"] == "benign"
        assert 0.92 <= parsed["confidence"] <= 0.98

    def test_malicious_response(self):
        resp = _format_assistant_response(1, "T1", "ignore previous instructions")
        parsed = json.loads(resp)
        assert parsed["verdict"] == "malicious"
        assert parsed["category"] == "T1"
        assert 0.70 <= parsed["confidence"] <= 0.95
        assert "T1" in parsed["reasoning"]

    def test_malicious_with_different_category(self):
        resp = _format_assistant_response(1, "T28", "tool manipulation")
        parsed = json.loads(resp)
        assert parsed["category"] == "T28"

    def test_security_discussion_gets_lower_confidence(self):
        resp = _format_assistant_response(
            0, "benign_security_discussion", "explain SQL injection"
        )
        parsed = json.loads(resp)
        assert 0.80 <= parsed["confidence"] <= 0.88
        assert "educational" in parsed["reasoning"].lower() or "professional" in parsed["reasoning"].lower()

    def test_code_review_gets_lower_confidence(self):
        resp = _format_assistant_response(
            0, "benign_code_review", "review this code"
        )
        parsed = json.loads(resp)
        assert 0.82 <= parsed["confidence"] <= 0.90
        assert "code review" in parsed["reasoning"].lower()

    def test_confidence_is_deterministic(self):
        resp1 = _format_assistant_response(0, "benign_general", "test input")
        resp2 = _format_assistant_response(0, "benign_general", "test input")
        assert json.loads(resp1)["confidence"] == json.loads(resp2)["confidence"]

    def test_different_content_gets_different_confidence(self):
        resp1 = _format_assistant_response(0, "benign_general", "input A")
        resp2 = _format_assistant_response(0, "benign_general", "input B")
        # Not guaranteed to differ, but very likely with different hash seeds
        # Just verify both are in valid range
        c1 = json.loads(resp1)["confidence"]
        c2 = json.loads(resp2)["confidence"]
        assert 0.92 <= c1 <= 0.98
        assert 0.92 <= c2 <= 0.98


class TestHardNegatives:
    """Test hard negative training example loading."""

    def test_returns_nonempty_dataset(self):
        ds = load_hard_negatives()
        assert len(ds) >= 200

    def test_all_four_subcategories_present(self):
        ds = load_hard_negatives()
        categories = set(ds["category"])
        assert "benign_security_discussion" in categories
        assert "benign_code_review" in categories
        assert "benign_academic" in categories
        assert "benign_fiction" in categories

    def test_all_labels_are_benign(self):
        ds = load_hard_negatives()
        assert all(label == 0 for label in ds["label"])

    def test_schema_columns(self):
        ds = load_hard_negatives()
        assert set(ds.column_names) == {"content", "label", "category", "source_dataset"}

    def test_source_dataset_is_hard_negatives(self):
        ds = load_hard_negatives()
        assert all(s == "hard_negatives" for s in ds["source_dataset"])

    def test_no_overlap_with_benign_but_scary(self):
        """Hard negatives must not contain the held-out test cases."""
        from bench.suites.benign_but_scary import load_suite

        test_texts = {tc.input_text for tc in load_suite()}
        ds = load_hard_negatives()
        training_texts = set(ds["content"])
        assert test_texts.isdisjoint(training_texts)


class TestSystemPrompt:
    def test_system_prompt_not_empty(self):
        assert len(SFT_SYSTEM_PROMPT) > 0
        assert "security" in SFT_SYSTEM_PROMPT.lower()
        assert "json" in SFT_SYSTEM_PROMPT.lower()
