"""Tokenizer pad-token helper shared by the trainer and the inference backend.

When ``pad_token_id == eos_token_id`` two things go wrong:

1. TRL's default training collator replaces ``pad_token_id`` in labels with
   ``-100`` (ignore_index). If pad and EOS are the same token, the trailing
   EOS of each example is masked and the model never learns to emit EOS
   and stop.
2. HuggingFace's batched ``generate()`` treats pad==eos as a legitimate
   stop signal inside the batch, so a short prompt padded on the right
   can trigger early termination for other sequences.

``resolve_distinct_pad_token`` ensures the tokenizer has a pad token
distinct from eos, preferring Qwen's existing ``<|endoftext|>`` and
falling back to adding a new ``<|pad|>`` special token if needed.
"""
from __future__ import annotations

from typing import Any

_QWEN_ENDOFTEXT = "<|endoftext|>"


def resolve_distinct_pad_token(tokenizer: Any) -> bool:
    """Ensure ``tokenizer.pad_token_id != tokenizer.eos_token_id``.

    Returns ``True`` if a brand-new ``<|pad|>`` token was added (caller must
    resize model embeddings). ``False`` if an existing token was promoted
    to pad or no change was needed.

    Raises ``RuntimeError`` if a distinct pad cannot be established.
    """
    need_fix = (
        tokenizer.pad_token is None
        or tokenizer.pad_token_id == tokenizer.eos_token_id
    )
    added_new = False
    if need_fix:
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        if _QWEN_ENDOFTEXT in vocab:
            tokenizer.pad_token = _QWEN_ENDOFTEXT
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
            added_new = True
    if (
        tokenizer.pad_token is None
        or tokenizer.pad_token_id == tokenizer.eos_token_id
    ):
        raise RuntimeError(
            "Unable to set a pad_token distinct from eos_token. "
            "Batched generation and training-label masking will misbehave."
        )
    return added_new
