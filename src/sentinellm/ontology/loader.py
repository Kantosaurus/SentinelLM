"""Load and validate ontology JSON files."""

from __future__ import annotations

import json
from pathlib import Path

from sentinellm.core.exceptions import OntologyError
from sentinellm.ontology.schema import Ontology

_DATA_DIR = Path(__file__).parent / "data"


def load_ontology(path: Path | str) -> Ontology:
    """Load an ontology from a JSON file."""
    p = Path(path)
    if not p.exists():
        raise OntologyError(f"Ontology file not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return Ontology.model_validate(data)
    except Exception as exc:
        raise OntologyError(f"Failed to load ontology: {exc}") from exc


def load_default_ontology() -> Ontology:
    """Load the bundled v1.0.0 ontology."""
    return load_ontology(_DATA_DIR / "ontology_v1.0.0.json")
