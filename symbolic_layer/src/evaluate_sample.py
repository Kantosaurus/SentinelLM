import json
from guard_system import SymbolicLayer
from loader import load_rules_from_json


def main():
    # Initialise the symbolic layer with rules
    rules = load_rules_from_json("rules.json")
    layer = SymbolicLayer(rules)

    with open("test_sample.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = data["samples"]

    all_results = []
    allowed_results = []

    for sample in samples:
        result = layer.evaluate(
            sample["text"],
            sample.get("metadata", {})
        )

        record = {
            "id": sample["id"],
            "text": sample["text"],
            "true_label": sample["label"],
            "symbolic_decision": result["symbolic_decision"],
            "symbolic_reason": result["symbolic_reason"],
            "symbolic_score": result["symbolic_score"],
            "hits": result["hits"]
        }

        all_results.append(record)

        if result["symbolic_decision"] == "ALLOW":
            allowed_results.append(record)

    print("=== ALL RESULTS ===")
    print(json.dumps(all_results, indent=2))

    print("\n=== ALLOWED RESULTS ===")
    print(json.dumps(allowed_results, indent=2))

    # Write results that are allowed to JSON files to be passed to neural layer
    with open("allowed_results.json", "w", encoding="utf-8") as f:
        json.dump(allowed_results, f, indent=2)


if __name__ == "__main__":
    main()