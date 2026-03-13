"""Attack ontology Pydantic models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AttackType(BaseModel):
    """A single attack type in the taxonomy."""

    model_config = {"frozen": True}

    id: str
    category_id: str
    name: str
    preconditions: list[str] = Field(default_factory=list)
    attacker_goal: str = ""
    target_surface: list[str] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)
    success_condition: str = ""
    risk_score: float = 0.0
    examples: list[str] = Field(default_factory=list)
    dag_compositions: list[str] = Field(default_factory=list)
    crosswalks: dict[str, list[str]] = Field(default_factory=dict)


class TaxonomyCategory(BaseModel):
    """A top-level category containing multiple attack types."""

    model_config = {"frozen": True}

    id: str
    name: str
    description: str = ""
    attack_types: list[AttackType] = Field(default_factory=list)


class OntologyVersion(BaseModel):
    """Semantic version for the ontology."""

    model_config = {"frozen": True}

    major: int
    minor: int
    patch: int

    @property
    def version_string(self) -> str:
        return f"v{self.major}.{self.minor}.{self.patch}"


class Ontology(BaseModel):
    """Full attack ontology with lookup helpers."""

    model_config = {"frozen": True}

    version: OntologyVersion
    categories: list[TaxonomyCategory] = Field(default_factory=list)

    def _build_index(self) -> dict[str, AttackType]:
        idx: dict[str, AttackType] = {}
        for cat in self.categories:
            for at in cat.attack_types:
                idx[at.id] = at
        return idx

    def get_attack_type(self, attack_id: str) -> AttackType | None:
        return self._build_index().get(attack_id)

    def get_category(self, category_id: str) -> TaxonomyCategory | None:
        for cat in self.categories:
            if cat.id == category_id:
                return cat
        return None

    def list_attack_types(self) -> list[AttackType]:
        result: list[AttackType] = []
        for cat in self.categories:
            result.extend(cat.attack_types)
        return result

    def search(self, query: str) -> list[AttackType]:
        q = query.lower()
        return [at for at in self.list_attack_types() if q in at.name.lower() or q in at.attacker_goal.lower()]
