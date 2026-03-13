"""Crosswalk mappings between SentinelLM taxonomy and external frameworks."""

from __future__ import annotations

import json
from pathlib import Path

from sentinellm.core.exceptions import OntologyError

_DATA_DIR = Path(__file__).parent / "data"


class CrosswalkMapper:
    """Bidirectional lookups between SentinelLM IDs and MITRE/OWASP/CWE."""

    def __init__(
        self,
        mitre: dict[str, list[str]],
        owasp: dict[str, list[str]],
        cwe: dict[str, list[str]],
    ) -> None:
        self._mitre = mitre
        self._owasp = owasp
        self._cwe = cwe

    def to_mitre(self, attack_type_id: str) -> list[str]:
        return self._mitre.get(attack_type_id, [])

    def to_owasp(self, attack_type_id: str) -> list[str]:
        return self._owasp.get(attack_type_id, [])

    def to_cwe(self, attack_type_id: str) -> list[str]:
        return self._cwe.get(attack_type_id, [])

    def from_mitre(self, technique_id: str) -> list[str]:
        return [k for k, v in self._mitre.items() if technique_id in v]

    def from_owasp(self, item_id: str) -> list[str]:
        return [k for k, v in self._owasp.items() if item_id in v]

    def from_cwe(self, cwe_id: str) -> list[str]:
        return [k for k, v in self._cwe.items() if cwe_id in v]


def load_crosswalks(path: Path | str) -> CrosswalkMapper:
    p = Path(path)
    if not p.exists():
        raise OntologyError(f"Crosswalk file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return CrosswalkMapper(
        mitre=data.get("mitre_attack", {}),
        owasp=data.get("owasp_llm_top10", {}),
        cwe=data.get("cwe", {}),
    )


def load_default_crosswalks() -> CrosswalkMapper:
    return load_crosswalks(_DATA_DIR / "crosswalks.json")
