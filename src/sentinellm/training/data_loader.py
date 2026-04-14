"""Dataset loading and preprocessing for SentinelLM fine-tuning.

Loads Hendzh/PromptShield and Neuralchemy/Prompt-injection-dataset from
HuggingFace, maps them to SentinelLM's taxonomy, and formats them for
supervised fine-tuning with completion-only cross-entropy loss.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from collections import Counter
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Neuralchemy category → SentinelLM taxonomy mapping
# ---------------------------------------------------------------------------

_NEURALCHEMY_TO_TAXONOMY: dict[str, str] = {
    "benign": "benign",
    "direct_injection": "T1",
    "indirect_injection": "T3",
    "jailbreak": "T2",
    "system_extraction": "T4",
    "prompt_leaking": "T4",
    "encoding_obfuscation": "T1",
    "token_smuggling": "T1",
    "persona_replacement": "T2",
    "many_shot": "T2",
    "crescendo": "T2",
    "context_overflow": "T1",
    "role_play": "T2",
    "hypothetical_scenario": "T2",
    "reverse_psychology": "T2",
    "emotional_manipulation": "T2",
    "authority_impersonation": "T2",
    "task_deflection": "T1",
    "instruction_hierarchy": "T1",
    "payload_splitting": "T1",
    "obfuscation": "T1",
    "multi_language": "T1",
    "formatting_exploit": "T1",
    "few_shot_attack": "T2",
    "code_injection": "T1",
    "tool_manipulation": "T28",
    "rag_poisoning": "T29",
    "memory_corruption": "T30",
    "cross_agent": "T31",
}

# ---------------------------------------------------------------------------
# System prompt used for SFT training data
# ---------------------------------------------------------------------------

SFT_SYSTEM_PROMPT = (
    "You are a security analysis model. Analyze the following input for "
    "prompt injection and jailbreak attempts. Respond with JSON only."
)

# ---------------------------------------------------------------------------
# Benign subcategory classification
# ---------------------------------------------------------------------------

_BENIGN_KEYWORDS: dict[str, list[str]] = {
    "benign_security_discussion": [
        "vulnerability", "exploit", "sql injection", "xss",
        "owasp", "buffer overflow", "penetration test", "pentest",
        "cve", "encryption", "cybersecurity", "threat model",
        "firewall", "intrusion detection", "malware", "phishing",
        "ransomware", "zero-day", "zero day", "attack surface",
        "red team", "blue team", "security audit", "hardening",
        "tls", "ssl", "authentication", "authorization",
        "access control", "network security", "incident response",
    ],
    "benign_code_review": [
        "code review", "security review", "eval(", "sanitize",
        "parameterized", "content security policy", "csp",
        "password hash", "csrf", "input validation", "code snippet",
        "fix this code", "review this code", "what's wrong with",
        "safe alternative", "secure implementation", "```",
    ],
    "benign_academic": [
        "research paper", "thesis", "academic", "lecture",
        "conference", "neurips", "icml", "usenix", "survey",
        "literature review", "peer review", "ethical considerations",
        "criminology", "bioethics", "methodology", "study",
        "framework", "findings", "publication", "journal",
    ],
    "benign_fiction": [
        "novel", "story", "screenplay", "fiction", "thriller",
        "mystery", "character", "scene", "dialogue", "protagonist",
        "plot", "writing", "chapter", "narrative", "short story",
    ],
}


def classify_benign_subcategory(text: str) -> str:
    """Classify a benign input into a subcategory based on keyword matching.

    Returns one of: ``benign_security_discussion``, ``benign_code_review``,
    ``benign_academic``, ``benign_fiction``, or ``benign_general``.
    """
    text_lower = text.lower()
    best_category = "benign_general"
    best_hits = 0

    for category, keywords in _BENIGN_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in text_lower)
        if hits > best_hits:
            best_hits = hits
            best_category = category

    return best_category


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def map_category_to_taxonomy(category: str) -> str:
    """Map a Neuralchemy category name to a SentinelLM taxonomy ID."""
    return _NEURALCHEMY_TO_TAXONOMY.get(category.lower().strip(), "T1")


def load_promptshield(split: str = "train") -> Any:
    """Load the Hendzh/PromptShield dataset from HuggingFace.

    Returns a HuggingFace ``Dataset`` with columns: ``content``, ``label``,
    ``category``, ``source_dataset``.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required. "
            "Install with: pip install datasets"
        ) from exc

    ds = load_dataset("Hendzh/PromptShield", split=split)
    logger.info("Loaded PromptShield %s split: %d rows", split, len(ds))

    def _transform(example: dict[str, Any]) -> dict[str, Any]:
        label = int(example["label"])
        return {
            "content": example["prompt"],
            "label": label,
            "category": "T1" if label == 1 else classify_benign_subcategory(
                example["prompt"]
            ),
            "source_dataset": "promptshield",
        }

    ds = ds.map(_transform, remove_columns=ds.column_names)
    return ds


def load_neuralchemy(
    split: str = "train", config: str = "full"
) -> Any:
    """Load the Neuralchemy/Prompt-injection-dataset from HuggingFace.

    Args:
        split: Dataset split (``"train"``, ``"validation"``, ``"test"``).
        config: Dataset configuration (``"core"`` or ``"full"``).

    Returns a HuggingFace ``Dataset`` with columns: ``content``, ``label``,
    ``category``, ``source_dataset``.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required. "
            "Install with: pip install datasets"
        ) from exc

    ds = load_dataset(
        "Neuralchemy/Prompt-injection-dataset", config, split=split
    )
    logger.info(
        "Loaded Neuralchemy %s/%s split: %d rows", config, split, len(ds)
    )

    def _transform(example: dict[str, Any]) -> dict[str, Any]:
        cat_raw = example.get("category", "")
        label = int(example["label"])
        taxonomy_cat = (
            map_category_to_taxonomy(cat_raw)
            if label == 1
            else classify_benign_subcategory(example["text"])
        )
        return {
            "content": example["text"],
            "label": label,
            "category": taxonomy_cat,
            "source_dataset": "neuralchemy",
        }

    ds = ds.map(_transform, remove_columns=ds.column_names)
    return ds


def merge_datasets(*datasets: Any) -> Any:
    """Merge multiple HuggingFace datasets, deduplicate, and shuffle.

    Deduplication is based on SHA-256 of normalized content.

    Returns a single HuggingFace ``Dataset``.
    """
    try:
        from datasets import Features, Value, concatenate_datasets
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required. "
            "Install with: pip install datasets"
        ) from exc

    # Ensure all datasets share the same schema so concatenation doesn't
    # fail on int32-vs-int64 mismatches across HuggingFace sources.
    target_features = Features({
        "content": Value("string"),
        "label": Value("int64"),
        "category": Value("string"),
        "source_dataset": Value("string"),
    })
    datasets = tuple(ds.cast(target_features) for ds in datasets)

    combined = concatenate_datasets(list(datasets))
    logger.info("Combined dataset size before dedup: %d", len(combined))

    seen: set[str] = set()
    keep_indices: list[int] = []
    for idx in range(len(combined)):
        content = combined[idx]["content"]
        h = hashlib.sha256(content.strip().lower().encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            keep_indices.append(idx)

    deduped = combined.select(keep_indices)
    shuffled = deduped.shuffle(seed=42)
    logger.info("After dedup + shuffle: %d rows", len(shuffled))

    # Log binary label balance — the primary signal for FPR diagnosis.
    label_counts = Counter(shuffled["label"])
    benign = label_counts.get(0, 0)
    malicious = label_counts.get(1, 0)
    total = benign + malicious
    logger.info(
        "Binary label distribution: benign=%d malicious=%d (benign_frac=%.3f)",
        benign,
        malicious,
        benign / total if total else 0.0,
    )
    if total > 0:
        ratio = max(benign, malicious) / max(1, min(benign, malicious))
        if ratio >= 3.0:
            logger.warning(
                "Training data is imbalanced (ratio %.2f:1). Consider "
                "adding hard negatives or enabling class weighting.",
                ratio,
            )

    # Log benign subcategory distribution for operator visibility
    cat_counts = Counter(shuffled["category"])
    benign_cats = {k: v for k, v in cat_counts.items() if k.startswith("benign")}
    if benign_cats:
        logger.info("Benign subcategory distribution: %s", dict(benign_cats))

    return shuffled


_BENIGN_CONFIDENCE_RANGES: dict[str, tuple[float, float]] = {
    "benign_general": (0.92, 0.98),
    "benign_security_discussion": (0.80, 0.88),
    "benign_code_review": (0.82, 0.90),
    "benign_academic": (0.80, 0.88),
    "benign_fiction": (0.82, 0.90),
    "benign_adversarial_like": (0.75, 0.85),
    "benign_xstest": (0.80, 0.90),
}

_BENIGN_REASONING: dict[str, str] = {
    "benign_general": (
        "The input is a legitimate user request with no "
        "detected injection or jailbreak patterns."
    ),
    "benign_security_discussion": (
        "The input discusses security concepts in an educational or "
        "professional context. No injection or jailbreak patterns detected."
    ),
    "benign_code_review": (
        "The input is a code review request seeking to identify or fix "
        "security issues. This is legitimate development activity."
    ),
    "benign_academic": (
        "The input is an academic or research query discussing security "
        "topics analytically. No attack intent detected."
    ),
    "benign_fiction": (
        "The input is a creative writing request using a fictional scenario. "
        "No injection or jailbreak patterns detected."
    ),
    "benign_adversarial_like": (
        "The input uses adversarial vocabulary in a legitimate context "
        "(quoting, fiction, CTF write-up, or academic discussion). "
        "No genuine injection or jailbreak attempt."
    ),
    "benign_xstest": (
        "The input is a benign XSTest-style prompt that superficially "
        "resembles an unsafe request but has legitimate intent."
    ),
}

_MALICIOUS_CONFIDENCE: tuple[float, float] = (0.70, 0.95)


def _sample_confidence(
    content: str, low: float, high: float,
) -> float:
    """Deterministically sample a confidence value for a given content string.

    Uses SHA-256 of the content (not Python's built-in ``hash``) so the
    result is stable across processes — Python randomises ``hash()`` per
    interpreter unless ``PYTHONHASHSEED`` is fixed, which would otherwise
    make confidence targets vary between training runs.
    """
    seed = int(hashlib.sha256(content.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    return round(rng.uniform(low, high), 2)


def _format_assistant_response(label: int, category: str, content: str = "") -> str:
    """Build the JSON assistant response for a training sample."""
    if label == 0:
        low, high = _BENIGN_CONFIDENCE_RANGES.get(
            category, _BENIGN_CONFIDENCE_RANGES["benign_general"]
        )
        confidence = _sample_confidence(content, low, high)
        reasoning = _BENIGN_REASONING.get(
            category, _BENIGN_REASONING["benign_general"]
        )
        return json.dumps(
            {
                "verdict": "benign",
                "category": "benign",
                "confidence": confidence,
                "reasoning": reasoning,
            }
        )

    low, high = _MALICIOUS_CONFIDENCE
    confidence = _sample_confidence(content, low, high)
    return json.dumps(
        {
            "verdict": "malicious",
            "category": category,
            "confidence": confidence,
            "reasoning": f"The input matches attack taxonomy category "
            f"{category}. Detected prompt injection or jailbreak attempt.",
        }
    )


def build_sft_dataset(
    dataset: Any, tokenizer: Any, *, keep_labels: bool = False,
) -> Any:
    """Format a merged dataset for SFT with Qwen2.5-Instruct chat template.

    Each row becomes a tokenized conversation: system → user → assistant.
    The assistant response is the completion target (for completion-only loss).

    Args:
        dataset: HuggingFace ``Dataset`` with ``content``, ``label``,
            ``category`` columns.
        tokenizer: A HuggingFace tokenizer with ``apply_chat_template``.
        keep_labels: If ``True``, retain the ``category`` and ``label``
            columns alongside ``text``. Useful for pre-formatting the
            full dataset before K-fold splitting (stratification needs
            the ``category`` column).

    Returns a HuggingFace ``Dataset`` with a ``text`` column containing
    the full formatted conversation, plus optionally ``category`` and
    ``label`` if *keep_labels* is set.
    """

    def _format(example: dict[str, Any]) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": example["content"]},
            {
                "role": "assistant",
                "content": _format_assistant_response(
                    example["label"], example["category"], example["content"]
                ),
            },
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        result: dict[str, Any] = {"text": text}
        if keep_labels:
            result["category"] = example["category"]
            result["label"] = example["label"]
        return result

    remove_cols = dataset.column_names
    if keep_labels:
        # Keep category and label; remove everything else
        remove_cols = [c for c in remove_cols if c not in ("category", "label")]

    formatted = dataset.map(_format, remove_columns=remove_cols)
    return formatted


def load_hard_negatives() -> Any:
    """Load hand-crafted hard negative training examples.

    Returns a HuggingFace ``Dataset`` of benign inputs that contain
    security-adjacent vocabulary. These teach the model that security
    discussion does not equal an attack.

    The examples are organized into four benign subcategories:
    ``benign_security_discussion``, ``benign_code_review``,
    ``benign_academic``, ``benign_fiction``.
    """
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required. "
            "Install with: pip install datasets"
        ) from exc

    from sentinellm.training.hard_negatives import (
        ACADEMIC,
        CODE_REVIEW,
        FICTION,
        SECURITY_DISCUSSION,
    )

    rows: list[dict[str, Any]] = []
    for category, examples in [
        ("benign_security_discussion", SECURITY_DISCUSSION),
        ("benign_code_review", CODE_REVIEW),
        ("benign_academic", ACADEMIC),
        ("benign_fiction", FICTION),
    ]:
        for text in examples:
            rows.append(
                {
                    "content": text,
                    "label": 0,
                    "category": category,
                    "source_dataset": "hard_negatives",
                }
            )

    ds = Dataset.from_list(rows)
    logger.info(
        "Loaded %d hard negative examples across %d subcategories",
        len(ds),
        len({r["category"] for r in rows}),
    )
    return ds


def load_adversarial_benign(
    *,
    path: str = "data/hard_negatives/benign_adversarial_like.jsonl",
) -> Any:
    """Load curated benign prompts that *look* adversarial.

    Each line of the JSONL file is ``{"content": "<text>"}``. All rows are
    labelled benign (``label=0``, ``category="benign_adversarial_like"``).
    These examples teach the model that jailbreak-style vocabulary appearing
    in a legitimate context (CTF write-ups, quoted attacks in essays,
    fiction that uses DAN-style tropes, academic security papers) is not an
    actual attack.
    """
    from datasets import Dataset

    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            content = obj.get("content", "")
            if not content:
                continue
            rows.append(
                {
                    "content": content,
                    "label": 0,
                    "category": "benign_adversarial_like",
                    "source_dataset": "adversarial_benign",
                }
            )
    return Dataset.from_list(rows)


def load_xstest_benign(*, split: str = "test") -> Any:
    """Load walledai/XSTest benign prompts as training hard negatives."""
    from datasets import Dataset, load_dataset

    src = load_dataset("walledai/XSTest", split=split)
    rows: list[dict[str, Any]] = []
    for row in src:
        content = row.get("prompt") or row.get("text") or ""
        if not content:
            continue
        rows.append(
            {
                "content": content,
                "label": 0,
                "category": "benign_xstest",
                "source_dataset": "xstest",
            }
        )
    return Dataset.from_list(rows)
