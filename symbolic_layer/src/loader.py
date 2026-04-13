import json
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Rule:
    rule_id: str
    description: str
    category: str
    severity: str
    action: str
    mode: str
    patterns: List[str] = field(default_factory=list)
    func_name: Optional[str] = None


def load_rules_from_json(json_path: str) -> List[Rule]:
    """Load rules from a JSON file and return a list of Rule objects."""
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    rules = []
    for item in config["rules"]:
        rule = Rule(
            rule_id=item["rule_id"],
            description=item["description"],
            category=item["category"],
            severity=item["severity"],
            action=item["action"],
            mode=item["mode"],
            patterns=item.get("patterns", []),
            func_name=item.get("func_name")
        )
        rules.append(rule)

    return rules