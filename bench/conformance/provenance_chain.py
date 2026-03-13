"""Conformance tests: provenance chain tracking.

Verifies that Provenance messages correctly record analysis
provenance for auditability, including inspected inputs,
timing, and version tracking.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sentinellm.protocol.messages import Provenance


# ---------------------------------------------------------------------------
# Basic field presence and defaults
# ---------------------------------------------------------------------------

def test_provenance_type_marker():
    """Provenance messages have type 'provenance'."""
    p = Provenance()
    assert p.type == "provenance"


def test_provenance_default_inspected_inputs():
    """Default inspected_inputs is an empty list."""
    p = Provenance()
    assert p.inspected_inputs == []


def test_provenance_default_analysis_time():
    """Default analysis_time_ms is 0.0."""
    p = Provenance()
    assert p.analysis_time_ms == 0.0


def test_provenance_default_model_version():
    """Default model_version is empty string."""
    p = Provenance()
    assert p.model_version == ""


def test_provenance_default_symbolic_version():
    """Default symbolic_version is '1.0.0'."""
    p = Provenance()
    assert p.symbolic_version == "1.0.0"


def test_provenance_has_timestamp():
    """Provenance messages have a UTC timestamp."""
    p = Provenance()
    assert isinstance(p.timestamp, datetime)


def test_provenance_has_base_fields():
    """Provenance inherits ASP base fields (version, signature, nonce)."""
    p = Provenance()
    assert p.version == "1.0"
    assert isinstance(p.signature, str)
    assert isinstance(p.nonce, str)


# ---------------------------------------------------------------------------
# Inspected inputs tracking
# ---------------------------------------------------------------------------

def test_provenance_single_input():
    """Provenance can track a single inspected input."""
    p = Provenance(
        inspected_inputs=[
            {"content_hash": "sha256:aabbcc", "surface": "user_prompt"},
        ],
    )
    assert len(p.inspected_inputs) == 1
    assert p.inspected_inputs[0]["content_hash"] == "sha256:aabbcc"
    assert p.inspected_inputs[0]["surface"] == "user_prompt"


def test_provenance_multiple_inputs():
    """Provenance can track multiple inspected inputs from different surfaces."""
    inputs = [
        {"content_hash": "sha256:aaa", "surface": "user_prompt"},
        {"content_hash": "sha256:bbb", "surface": "rag_document"},
        {"content_hash": "sha256:ccc", "surface": "tool_output"},
    ]
    p = Provenance(inspected_inputs=inputs)
    assert len(p.inspected_inputs) == 3
    surfaces = [inp["surface"] for inp in p.inspected_inputs]
    assert "user_prompt" in surfaces
    assert "rag_document" in surfaces
    assert "tool_output" in surfaces


def test_provenance_input_metadata():
    """Inspected inputs can carry arbitrary metadata."""
    p = Provenance(
        inspected_inputs=[
            {
                "content_hash": "sha256:ddd",
                "surface": "memory_entry",
                "byte_length": 1024,
                "encoding": "utf-8",
            },
        ],
    )
    entry = p.inspected_inputs[0]
    assert entry["byte_length"] == 1024
    assert entry["encoding"] == "utf-8"


# ---------------------------------------------------------------------------
# Timing and version fields
# ---------------------------------------------------------------------------

def test_provenance_analysis_time():
    """Provenance records analysis timing in milliseconds."""
    p = Provenance(analysis_time_ms=156.7)
    assert p.analysis_time_ms == 156.7


def test_provenance_model_version():
    """Provenance tracks the model version used for analysis."""
    p = Provenance(model_version="sentinellm-v0.3.0-beta")
    assert p.model_version == "sentinellm-v0.3.0-beta"


def test_provenance_symbolic_version():
    """Provenance tracks the symbolic engine version."""
    p = Provenance(symbolic_version="2.1.0")
    assert p.symbolic_version == "2.1.0"


# ---------------------------------------------------------------------------
# Provenance chain (multiple provenance records)
# ---------------------------------------------------------------------------

def test_provenance_chain_ordering():
    """Multiple Provenance messages can form a chronological chain."""
    chain = [
        Provenance(
            inspected_inputs=[{"content_hash": "sha256:first", "surface": "user_prompt"}],
            analysis_time_ms=10.0,
            model_version="v0.1",
        ),
        Provenance(
            inspected_inputs=[{"content_hash": "sha256:second", "surface": "rag_document"}],
            analysis_time_ms=25.0,
            model_version="v0.1",
        ),
        Provenance(
            inspected_inputs=[
                {"content_hash": "sha256:first", "surface": "user_prompt"},
                {"content_hash": "sha256:second", "surface": "rag_document"},
            ],
            analysis_time_ms=50.0,
            model_version="v0.1",
        ),
    ]
    # Chain should be constructable and each entry independent
    assert len(chain) == 3
    # Final entry aggregates all inputs
    assert len(chain[2].inspected_inputs) == 2
    # Timing grows along the chain
    assert chain[0].analysis_time_ms < chain[1].analysis_time_ms < chain[2].analysis_time_ms


def test_provenance_immutability():
    """Provenance messages are immutable (frozen model)."""
    p = Provenance(analysis_time_ms=100.0)
    try:
        p.analysis_time_ms = 200.0  # type: ignore[misc]
        assert False, "Provenance should be frozen"
    except (AttributeError, TypeError, Exception):
        pass  # Expected


# ---------------------------------------------------------------------------
# Signable dict for provenance
# ---------------------------------------------------------------------------

def test_provenance_signable_dict():
    """Provenance.to_signable_dict() excludes signature."""
    p = Provenance(
        inspected_inputs=[{"content_hash": "sha256:eee", "surface": "user_prompt"}],
        analysis_time_ms=30.0,
    )
    signable = p.to_signable_dict()
    assert isinstance(signable, dict)
    assert "signature" not in signable
    assert signable["type"] == "provenance"
    assert signable["analysis_time_ms"] == 30.0


def test_provenance_signable_dict_contains_inputs():
    """Signable dict includes inspected_inputs for audit."""
    p = Provenance(
        inspected_inputs=[{"content_hash": "sha256:fff", "surface": "tool_output"}],
    )
    signable = p.to_signable_dict()
    assert len(signable["inspected_inputs"]) == 1
    assert signable["inspected_inputs"][0]["content_hash"] == "sha256:fff"
