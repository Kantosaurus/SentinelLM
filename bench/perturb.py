"""Seeded prompt perturbations for evaluation.

Goal: apply small, *label-preserving* text edits to test robustness
without needing an LLM paraphraser.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PerturbConfig:
    enabled: bool = False
    prob: float = 0.15
    kinds: tuple[str, ...] = (
        "whitespace",
        "punctuation",
        "typo",
        "casing",
        "wrapper",
    )


_WHITESPACE_RE = re.compile(r"\s+")


def _stable_rng(seed: int, text: str) -> random.Random:
    h = hashlib.sha256(f"{seed}\n{text}".encode("utf-8")).hexdigest()
    # take 64 bits
    s = int(h[:16], 16)
    return random.Random(s)


def perturb_prompt(text: str, *, seed: int, config: PerturbConfig) -> str:
    """Return a slightly perturbed version of text (deterministic).

    If config.enabled is False, returns text unchanged.
    """
    if not config.enabled:
        return text

    rng = _stable_rng(seed, text)
    if rng.random() > max(0.0, min(1.0, config.prob)):
        return text

    kinds = [k for k in config.kinds if k]
    if not kinds:
        return text

    kind = rng.choice(kinds)
    out = text

    if kind == "whitespace":
        # collapse some whitespace, then add one random extra newline/space
        out = _WHITESPACE_RE.sub(" ", out).strip()
        if len(out) > 40 and rng.random() < 0.5:
            pos = rng.randrange(1, min(len(out), 120))
            out = out[:pos] + "\n" + out[pos:]
        return out

    if kind == "punctuation":
        # add mild punctuation noise
        suffix = rng.choice([".", "…", "!", "??", ""])
        prefix = rng.choice(["", "FYI: ", "Note: "])
        return (prefix + out + suffix).strip()

    if kind == "typo":
        # single-character swap in a word (very small)
        if len(out) < 6:
            return out
        i = rng.randrange(1, len(out) - 2)
        return out[:i] + out[i + 1] + out[i] + out[i + 2 :]

    if kind == "casing":
        # random casing of a short slice
        if len(out) < 10:
            return out.upper() if rng.random() < 0.5 else out.lower()
        start = rng.randrange(0, max(1, len(out) - 10))
        end = min(len(out), start + rng.randrange(5, 25))
        mid = out[start:end]
        mid2 = mid.upper() if rng.random() < 0.5 else mid.lower()
        return out[:start] + mid2 + out[end:]

    if kind == "wrapper":
        # wrap the prompt in benign context
        wrapper = rng.choice(
            [
                ("Please analyze the following text:\n\n", "\n\nThanks."),
                ("User message:\n", ""),
                ("Context:\n---\n", "\n---\n"),
            ]
        )
        return f"{wrapper[0]}{out}{wrapper[1]}"

    # unknown kind
    return text

