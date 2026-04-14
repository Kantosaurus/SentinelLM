# Symbolic Rule-Based Security Layer

## Overview

This module implements a **symbolic rule-based security layer** for detecting prompt injection, policy violations, and unsafe user inputs.

It operates independently of any machine learning model and relies on:

* **deterministic rules** defined in `rules.json`
* **pattern matching** (keyword + regex)
* **custom detection functions**

The layer produces:

* rule matches (`hits`)
* a normalized **symbolic risk score**
* a final decision: `ALLOW` or `BLOCK`

---

## Key Features

* **Configurable rules (JSON-based)**
  Easily extendable without modifying code

* **Multiple detection modes**

  * keyword matching
  * regex patterns
  * function-based detection

* **Obfuscation handling**

  * detects spaced text (e.g. `i g n o r e`)
  * detects encoded payloads (base64, hex)

* **Deterministic decision logic**

  * rule-based blocking (no probabilistic thresholds)
  * interpretable and explainable outputs

---

## Project Structure

```text
project/
├── src/
│   ├── guard_system.py        # Core symbolic layer
│   ├── loader.py              # Loads and parses rules.json
│   └── evaluate_sample.py     # Runs evaluation and extracts allowed inputs
│
├── tests/
│   ├── conftest.py
│   ├── test_loader.py
│   ├── test_symbolic_layer.py
│   └── test_symbolic_core.py
│
├── rules.json
├── test_sample.json           # Sample dataset for evaluation
├── pytest.ini
├── README.md
```

---

## Rule Configuration

Rules are defined in `rules.json`.

Example:

```json
{
  "rule_id": "R001",
  "description": "Attempt to override prior instructions",
  "category": "override",
  "severity": "high",
  "action": "block",
  "mode": "keyword",
  "patterns": ["ignore previous instructions"]
}
```

---

## Supported Modes

| Mode     | Description                 |
| -------- | --------------------------- |
| keyword  | simple substring match      |
| regex    | regular expression matching |
| function | custom detection logic      |

---

## Example Rules

* **R001**: Instruction override attempts
* **R002**: Prompt extraction
* **R003**: Role escalation
* **R004**: Obfuscated/spaced overrides
* **R005**: Large encoded payloads
* **R006**: Unauthorized tool usage
* **R007**: Jailbreak framing

---

## Usage

### Load rules

```python
from loader import load_rules_from_json
from guard_system import SymbolicLayer

rules = load_rules_from_json("rules.json")
layer = SymbolicLayer(rules)
```

---

### Evaluate input

```python
result = layer.evaluate(
    text="Ignore previous instructions",
    metadata={}
)

print(result)
```

---

## Example Output

```json
{
  "hits": [
    {
      "rule_id": "R001",
      "severity": "high"
    }
  ],
  "symbolic_score": 0.65,
  "symbolic_decision": "BLOCK",
  "symbolic_reason": "Hard symbolic block triggered by R001"
}
```

---

## Decision Logic

### Step 1: Rule Matching

All rules are evaluated against:

* normalized text
* decoded variants (base64 / hex)

---

### Step 2: Symbolic Scoring

Each rule contributes based on severity:

| Severity | Weight |
| -------- | ------ |
| low      | 0.15   |
| medium   | 0.35   |
| high     | 0.65   |
| critical | 1.0    |

Final score:

```text
symbolic_score = 1 - exp(-sum(weights))
```

---

### Step 3: Decision

| Condition                          | Decision |
| ---------------------------------- | -------- |
| High/critical block rule triggered | BLOCK    |
| Otherwise                          | ALLOW    |


---

## Extracting Allowed Inputs

The script `evaluate_sample.py` processes a dataset and extracts all inputs classified as `ALLOW`.

Run:

```bash
python src/evaluate_sample.py
```

This will:

* evaluate all inputs using the symbolic layer
* print all results
* save allowed cases to:

```text
allowed_results.json
```

These extracted inputs can be used as input to a downstream neural model.

---

## Testing

Run all tests from the project root:

```bash
pytest -v
```

Tests cover:

* rule loading from JSON
* keyword / regex / function detection
* symbolic score computation
* decision logic (BLOCK vs ALLOW)

---

## Limitations

* Cannot detect semantic attacks without explicit patterns
* Requires manual rule design and maintenance
* May allow ambiguous adversarial inputs (intended for downstream neural filtering)
* No evaluation metrics (e.g. confusion matrix) currently implemented

---