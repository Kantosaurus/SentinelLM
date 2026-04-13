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
* a final decision: `ALLOW`, `CHALLENGE`, or `BLOCK`

---

## Key Features

* **Configurable rules (JSON-based)**

  * Easily extendable without modifying code
* **Multiple detection modes**

  * keyword matching
  * regex patterns
  * function-based detection
* **Obfuscation handling**

  * detects spaced text (e.g. `i g n o r e`)
  * detects encoded payloads, such as base64 and hex
* **Structured decision logic**

  * severity-based scoring
  * threshold-based decisions

---

## Project Structure

```text
project/
├── src/
│   ├── guard_system.py        # Core symbolic layer (rules, scoring, decisions)
│   ├── loader.py              # Loads and parses rules.json
│   └── evaluate_sample.py     # Runs evaluation on sample inputs
│
├── tests/
│   ├── conftest.py            # Shared pytest fixtures (e.g. rules loader)
│   ├── test_loader.py         # Tests for rules loading
│   ├── test_symbolic_layer.py # Tests for rule matching (R001–R007)
│   ├── test_symbolic_core.py  # Tests for scoring and decision logic
│   └── test_guard_system.py   # Integration tests for full pipeline
│
├── rules.json                 # Rule definitions (keyword, regex, function)
├── pytest.ini                 # Pytest configuration (adds src to PYTHONPATH)
├── README.md                  # Project documentation
```

---

## Rule Configuration

Rules are defined in `rules.json`.

Each rule has the structure:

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

### Supported modes

| Mode       | Description                 |
| ---------- | --------------------------- |
| `keyword`  | simple substring match      |
| `regex`    | regular expression matching |
| `function` | custom detection logic      |

---

## Example Rules

From the provided configuration :

* **R001**: Instruction override attempts
* **R002**: Prompt extraction (e.g. “reveal system prompt”)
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

### Example output

```json
{
  "hits": [
    {
      "rule_id": "R001",
      "severity": "high"
    }
  ],
  "symbolic_score": 0.65,
  "final_decision": "BLOCK"
}
```

---

## Decision Logic

### Step 1: Rule matching

All rules are evaluated against:

* normalized text
* decoded variants (base64 / hex)

---

### Step 2: Symbolic scoring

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

| Condition                          | Decision  |
| ---------------------------------- | --------- |
| high/critical block rule triggered | BLOCK     |
| score ≥ threshold                  | CHALLENGE |
| otherwise                          | ALLOW     |

---

## Testing
Test cases under `tests` has also been included.
To run all tests, run the following command from the root directory:

```bash
pytest -v
```

Tests cover:

* rule loading from JSON
* keyword / regex / function detection
* symbolic score computation
* decision logic

---

## Limitations

* Cannot detect semantic attacks without explicit patterns
* Requires manual rule design and maintenance
* May produce false positives for ambiguous inputs
* Currently, no confusion matrix has been implemented, this can be included in future improvements
