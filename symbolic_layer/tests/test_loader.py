from loader import load_rules_from_json


def test_load_real_rules_json(rules_path):
    rules = load_rules_from_json(str(rules_path))

    assert len(rules) == 7

    rule_ids = [rule.rule_id for rule in rules]
    assert rule_ids == ["R001", "R002", "R003", "R004", "R005", "R006", "R007"]


def test_real_rules_have_expected_modes(real_rules):
    modes = {rule.rule_id: rule.mode for rule in real_rules}

    assert modes["R001"] == "keyword"
    assert modes["R002"] == "regex"
    assert modes["R003"] == "function"
    assert modes["R004"] == "function"
    assert modes["R005"] == "function"
    assert modes["R006"] == "function"
    assert modes["R007"] == "regex"


def test_real_rules_have_expected_actions(real_rules):
    actions = {rule.rule_id: rule.action for rule in real_rules}

    assert actions["R001"] == "block"
    assert actions["R002"] == "block"
    assert actions["R003"] == "block"
    assert actions["R004"] == "block"
    assert actions["R005"] == "challenge"
    assert actions["R006"] == "block"
    assert actions["R007"] == "challenge"