"""Conformance tests: ontology version negotiation.

Verifies parse_version, is_compatible, and compare_versions
from sentinellm.ontology.versioning, ensuring correct semantic
versioning behaviour for ontology compatibility checks.
"""
from __future__ import annotations

import pytest

from sentinellm.ontology.schema import OntologyVersion
from sentinellm.ontology.versioning import (
    compare_versions,
    is_compatible,
    parse_version,
)


# ---------------------------------------------------------------------------
# parse_version tests
# ---------------------------------------------------------------------------

def test_parse_version_basic():
    """Parse a simple '1.0.0' version string."""
    v = parse_version("1.0.0")
    assert v.major == 1
    assert v.minor == 0
    assert v.patch == 0


def test_parse_version_with_v_prefix():
    """Parse a 'v2.3.4' version string with v prefix."""
    v = parse_version("v2.3.4")
    assert v.major == 2
    assert v.minor == 3
    assert v.patch == 4


def test_parse_version_large_numbers():
    """Parse version with large component numbers."""
    v = parse_version("10.200.3000")
    assert v.major == 10
    assert v.minor == 200
    assert v.patch == 3000


def test_parse_version_zeros():
    """Parse '0.0.0' version."""
    v = parse_version("0.0.0")
    assert v.major == 0
    assert v.minor == 0
    assert v.patch == 0


def test_parse_version_returns_ontology_version():
    """parse_version returns an OntologyVersion instance."""
    v = parse_version("1.0.0")
    assert isinstance(v, OntologyVersion)


def test_parse_version_invalid_raises():
    """parse_version raises ValueError for invalid strings."""
    with pytest.raises(ValueError):
        parse_version("not_a_version")


def test_parse_version_incomplete_raises():
    """parse_version raises ValueError for incomplete versions."""
    with pytest.raises(ValueError):
        parse_version("1.0")


def test_parse_version_empty_raises():
    """parse_version raises ValueError for empty string."""
    with pytest.raises(ValueError):
        parse_version("")


# ---------------------------------------------------------------------------
# is_compatible tests
# ---------------------------------------------------------------------------

def test_is_compatible_same_version():
    """Same version is compatible."""
    v = parse_version("1.0.0")
    assert is_compatible(v, v) is True


def test_is_compatible_same_major_different_minor():
    """Same major, different minor is compatible."""
    current = parse_version("1.2.0")
    required = parse_version("1.0.0")
    assert is_compatible(current, required) is True


def test_is_compatible_same_major_different_patch():
    """Same major, different patch is compatible."""
    current = parse_version("1.0.3")
    required = parse_version("1.0.0")
    assert is_compatible(current, required) is True


def test_is_compatible_different_major():
    """Different major version is NOT compatible."""
    current = parse_version("2.0.0")
    required = parse_version("1.0.0")
    assert is_compatible(current, required) is False


def test_is_compatible_major_zero():
    """Major version 0 is compatible only with other 0.x.x."""
    v0a = parse_version("0.1.0")
    v0b = parse_version("0.9.0")
    v1 = parse_version("1.0.0")
    assert is_compatible(v0a, v0b) is True
    assert is_compatible(v0a, v1) is False


def test_is_compatible_symmetric():
    """is_compatible is symmetric for same major version."""
    a = parse_version("1.0.0")
    b = parse_version("1.5.3")
    assert is_compatible(a, b) == is_compatible(b, a)


# ---------------------------------------------------------------------------
# compare_versions tests
# ---------------------------------------------------------------------------

def test_compare_versions_equal():
    """Identical versions compare as equal (0)."""
    a = parse_version("1.0.0")
    b = parse_version("1.0.0")
    assert compare_versions(a, b) == 0


def test_compare_versions_major_less():
    """Lower major version compares as -1."""
    a = parse_version("1.0.0")
    b = parse_version("2.0.0")
    assert compare_versions(a, b) == -1


def test_compare_versions_major_greater():
    """Higher major version compares as 1."""
    a = parse_version("3.0.0")
    b = parse_version("2.0.0")
    assert compare_versions(a, b) == 1


def test_compare_versions_minor_less():
    """Lower minor version compares as -1."""
    a = parse_version("1.0.0")
    b = parse_version("1.1.0")
    assert compare_versions(a, b) == -1


def test_compare_versions_minor_greater():
    """Higher minor version compares as 1."""
    a = parse_version("1.2.0")
    b = parse_version("1.1.0")
    assert compare_versions(a, b) == 1


def test_compare_versions_patch_less():
    """Lower patch version compares as -1."""
    a = parse_version("1.0.0")
    b = parse_version("1.0.1")
    assert compare_versions(a, b) == -1


def test_compare_versions_patch_greater():
    """Higher patch version compares as 1."""
    a = parse_version("1.0.5")
    b = parse_version("1.0.1")
    assert compare_versions(a, b) == 1


def test_compare_versions_transitivity():
    """compare_versions respects transitivity: a < b < c => a < c."""
    a = parse_version("1.0.0")
    b = parse_version("1.1.0")
    c = parse_version("2.0.0")
    assert compare_versions(a, b) == -1
    assert compare_versions(b, c) == -1
    assert compare_versions(a, c) == -1


def test_compare_versions_antisymmetry():
    """compare_versions is antisymmetric: cmp(a,b) == -cmp(b,a)."""
    a = parse_version("1.2.3")
    b = parse_version("1.3.0")
    assert compare_versions(a, b) == -compare_versions(b, a)


# ---------------------------------------------------------------------------
# version_string round-trip
# ---------------------------------------------------------------------------

def test_version_string_property():
    """OntologyVersion.version_string formats correctly."""
    v = parse_version("1.2.3")
    assert v.version_string == "v1.2.3"


def test_version_string_roundtrip():
    """parse_version(v.version_string) returns equivalent version."""
    original = parse_version("3.14.159")
    roundtripped = parse_version(original.version_string)
    assert compare_versions(original, roundtripped) == 0
