"""Tests for the attack ontology: schema, loader, DAG, crosswalks, versioning."""
import json
from pathlib import Path

import pytest

from sentinellm.ontology.schema import AttackType, Ontology, OntologyVersion, TaxonomyCategory
from sentinellm.ontology.loader import load_default_ontology, load_ontology
from sentinellm.ontology.dag import AttackDAG
from sentinellm.ontology.crosswalk import CrosswalkMapper, load_default_crosswalks
from sentinellm.ontology.versioning import parse_version, is_compatible, compare_versions
from sentinellm.core.exceptions import OntologyError


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class TestOntologyLoader:

    def test_load_default_ontology(self):
        """The bundled ontology loads without error and returns an Ontology."""
        onto = load_default_ontology()
        assert isinstance(onto, Ontology)
        assert onto.version.major == 1

    def test_ontology_has_31_categories(self):
        """The v1.0.0 ontology should contain exactly 31 categories."""
        onto = load_default_ontology()
        assert len(onto.categories) == 31

    def test_attack_type_fields(self):
        """Each attack type should have required fields populated."""
        onto = load_default_ontology()
        for cat in onto.categories:
            for at in cat.attack_types:
                assert at.id, "Attack type must have an id"
                assert at.category_id == cat.id, (
                    f"Attack {at.id} category_id should match parent"
                )
                assert at.name, "Attack type must have a name"
                assert at.risk_score >= 0.0, "risk_score must be non-negative"

    def test_get_attack_type_by_id(self):
        """Look up a specific attack type by its ID."""
        onto = load_default_ontology()
        at = onto.get_attack_type("T1.01")
        assert at is not None
        assert at.name == "System Prompt Override"
        assert at.category_id == "T1"

    def test_get_attack_type_missing_returns_none(self):
        onto = load_default_ontology()
        assert onto.get_attack_type("DOES-NOT-EXIST") is None

    def test_get_category_by_id(self):
        """Look up a category by its ID."""
        onto = load_default_ontology()
        cat = onto.get_category("T2")
        assert cat is not None
        assert cat.name == "Jailbreaking"
        assert len(cat.attack_types) > 0

    def test_get_category_missing_returns_none(self):
        onto = load_default_ontology()
        assert onto.get_category("T999") is None

    def test_ontology_search(self):
        """Search should match on name or attacker_goal."""
        onto = load_default_ontology()
        results = onto.search("jailbreak")
        assert len(results) > 0
        # At least one result should contain 'jailbreak' in name
        names_lower = [r.name.lower() for r in results]
        assert any("jailbreak" in n for n in names_lower)

    def test_ontology_search_no_results(self):
        onto = load_default_ontology()
        results = onto.search("xyzzy_nonexistent_term")
        assert results == []

    def test_load_ontology_missing_file(self):
        """Loading a non-existent file raises OntologyError."""
        with pytest.raises(OntologyError):
            load_ontology("/nonexistent/path/to/ontology.json")


# ---------------------------------------------------------------------------
# DAG
# ---------------------------------------------------------------------------

class TestAttackDAG:

    def test_dag_add_and_query(self):
        """Add nodes and edges, then query reachable chain."""
        dag = AttackDAG()
        dag.add_attack_type("A")
        dag.add_attack_type("B")
        dag.add_attack_type("C")
        dag.add_composition("A", "B")
        dag.add_composition("B", "C")

        chain = dag.get_chain("A")
        assert "A" in chain
        assert "B" in chain
        assert "C" in chain
        assert len(chain) == 3

    def test_dag_get_chain_missing_node(self):
        dag = AttackDAG()
        assert dag.get_chain("MISSING") == []

    def test_dag_partial_match(self):
        """partial_match should return chains that overlap with observed types."""
        dag = AttackDAG()
        dag.add_attack_type("A")
        dag.add_attack_type("B")
        dag.add_attack_type("C")
        dag.add_composition("A", "B")
        dag.add_composition("B", "C")

        matches = dag.partial_match(["B", "C"])
        assert len(matches) > 0
        # Multiple chains match; A->B->C has 2/3 overlap, B->C has 2/2 overlap
        roots = {root for root, _ in matches}
        assert "A" in roots or "B" in roots

    def test_dag_partial_match_empty_observed(self):
        dag = AttackDAG()
        dag.add_attack_type("A")
        dag.add_attack_type("B")
        dag.add_composition("A", "B")
        assert dag.partial_match([]) == []

    def test_dag_build_from_ontology(self):
        """Building from the real ontology should populate nodes."""
        onto = load_default_ontology()
        dag = AttackDAG()
        dag.build_from_ontology(onto)
        # Should have at least as many nodes as attack types
        assert dag.node_count >= len(onto.list_attack_types())


# ---------------------------------------------------------------------------
# Crosswalks
# ---------------------------------------------------------------------------

class TestCrosswalks:

    def test_crosswalk_mitre(self):
        """MITRE mapping should return known technique IDs."""
        cw = load_default_crosswalks()
        mitre_ids = cw.to_mitre("T1.01")
        assert isinstance(mitre_ids, list)
        assert len(mitre_ids) > 0
        assert "T1059" in mitre_ids

    def test_crosswalk_owasp(self):
        cw = load_default_crosswalks()
        owasp_ids = cw.to_owasp("T1.01")
        assert "LLM01" in owasp_ids

    def test_crosswalk_cwe(self):
        cw = load_default_crosswalks()
        cwe_ids = cw.to_cwe("T1.01")
        assert "CWE-74" in cwe_ids

    def test_crosswalk_reverse_mitre(self):
        """from_mitre should find SentinelLM IDs that map to the given technique."""
        cw = load_default_crosswalks()
        sentinel_ids = cw.from_mitre("T1059")
        assert "T1.01" in sentinel_ids

    def test_crosswalk_missing_id(self):
        cw = load_default_crosswalks()
        assert cw.to_mitre("NONEXISTENT") == []


# ---------------------------------------------------------------------------
# Versioning
# ---------------------------------------------------------------------------

class TestVersioning:

    def test_version_parse(self):
        v = parse_version("v1.2.3")
        assert v.major == 1
        assert v.minor == 2
        assert v.patch == 3

    def test_version_parse_no_prefix(self):
        v = parse_version("1.0.0")
        assert v.major == 1

    def test_version_parse_invalid(self):
        with pytest.raises(ValueError):
            parse_version("not-a-version")

    def test_version_compatibility(self):
        v1 = parse_version("v1.0.0")
        v2 = parse_version("v1.5.0")
        v3 = parse_version("v2.0.0")
        assert is_compatible(v2, v1) is True
        assert is_compatible(v3, v1) is False

    def test_version_compare(self):
        v1 = parse_version("v1.0.0")
        v2 = parse_version("v1.1.0")
        v3 = parse_version("v1.1.0")
        assert compare_versions(v1, v2) == -1
        assert compare_versions(v2, v1) == 1
        assert compare_versions(v2, v3) == 0

    def test_version_string_property(self):
        v = OntologyVersion(major=2, minor=3, patch=4)
        assert v.version_string == "v2.3.4"
