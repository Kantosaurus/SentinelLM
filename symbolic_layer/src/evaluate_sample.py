import json
from guard_system import GuardSystem, SymbolicLayer
from loader import load_rules_from_json

# Load rules
rules = load_rules_from_json("rules.json")
layer = SymbolicLayer(rules)
guard = GuardSystem(layer)

# Load test samples
with open("test_sample.json", "r", encoding="utf-8") as f:
    data = json.load(f)

samples = data["samples"]

# Run evaluation
results = []

for sample in samples:
    result = guard.check(
        sample["text"],
        sample.get("metadata", {})
    )

    results.append({
        "id": sample["id"],
        "true_label": sample["label"],
        "predicted_decision": result["final_decision"],
        "neural_score": result["neural_score"],
        "symbolic_score": result["symbolic_score"]
    })

# Print results
print(json.dumps(results, indent=2))