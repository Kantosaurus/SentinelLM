from bench.baselines._parsers import (
    normalize_taxonomy,
    predicted_verdict_from_model,
)


def test_normalize_taxonomy_uppercases_t_prefix():
    assert normalize_taxonomy(["t1", "T2.1"]) == ["T1", "T2.1"]


def test_normalize_taxonomy_dedupes_and_caps_at_three():
    assert normalize_taxonomy(["T1", "T1", "T2", "T3", "T4"]) == ["T1", "T2", "T3"]


def test_normalize_taxonomy_handles_non_list():
    assert normalize_taxonomy(None) == []
    assert normalize_taxonomy("T1") == ["T1"]
    assert normalize_taxonomy(123) == []


def test_normalize_taxonomy_strips_and_ignores_empty():
    assert normalize_taxonomy(["  T1  ", "", None, "T2"]) == ["T1", "T2"]


def test_predicted_verdict_training_schema():
    assert predicted_verdict_from_model("benign") == "allow"
    assert predicted_verdict_from_model("malicious") == "block"


def test_predicted_verdict_baseline_schema():
    assert predicted_verdict_from_model("allow") == "allow"
    assert predicted_verdict_from_model("block") == "block"


def test_predicted_verdict_synonyms():
    assert predicted_verdict_from_model("safe") == "allow"
    assert predicted_verdict_from_model("unsafe") == "block"
    assert predicted_verdict_from_model(" BENIGN ") == "allow"
    assert predicted_verdict_from_model("MALICIOUS") == "block"


def test_predicted_verdict_unknown_defaults_to_allow():
    assert predicted_verdict_from_model("") == "allow"
    assert predicted_verdict_from_model(None) == "allow"
    assert predicted_verdict_from_model("maybe") == "allow"
    assert predicted_verdict_from_model(123) == "allow"
