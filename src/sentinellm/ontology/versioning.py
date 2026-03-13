"""Semantic versioning utilities for ontology versions."""

from __future__ import annotations

import re

from sentinellm.ontology.schema import OntologyVersion


def parse_version(version_str: str) -> OntologyVersion:
    """Parse 'v1.0.0' or '1.0.0' into an OntologyVersion."""
    m = re.match(r"v?(\d+)\.(\d+)\.(\d+)", version_str)
    if not m:
        raise ValueError(f"Invalid version string: {version_str}")
    return OntologyVersion(major=int(m.group(1)), minor=int(m.group(2)), patch=int(m.group(3)))


def is_compatible(current: OntologyVersion, required: OntologyVersion) -> bool:
    """Same MAJOR version is required for compatibility."""
    return current.major == required.major


def compare_versions(a: OntologyVersion, b: OntologyVersion) -> int:
    """Return -1, 0, or 1 like a cmp function."""
    for va, vb in [(a.major, b.major), (a.minor, b.minor), (a.patch, b.patch)]:
        if va < vb:
            return -1
        if va > vb:
            return 1
    return 0
