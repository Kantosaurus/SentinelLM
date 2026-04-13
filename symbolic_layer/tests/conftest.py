from pathlib import Path

import pytest

from loader import load_rules_from_json


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def rules_path(project_root: Path) -> Path:
    return project_root / "rules.json"


@pytest.fixture
def real_rules(rules_path: Path):
    return load_rules_from_json(str(rules_path))