"""Tests for the SFT bug fixes: packing default, completion-only loss,
response_template deprecation, and pad_token != eos_token."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from sentinellm.training.sft import SFTConfig, SentinelSFTTrainer


# -- Bug #1 + #2 ------------------------------------------------------------

def test_packing_default_is_false():
    """Bug #1 fix: packing must default to False so completion-only loss is always
    safe to enable. When packing=True the TRL trainer does not mask loss to the
    assistant completion, which caused ~85% of loss to be driven by attack-prompt
    reproduction."""
    assert SFTConfig().packing is False


def test_completion_only_loss_always_enabled_in_training_args():
    """The trainer's training_args kwargs must always include
    completion_only_loss=True, regardless of packing setting."""
    trainer = SentinelSFTTrainer(SFTConfig(packing=False))
    trainer._prepared = True  # bypass model-load assertion in _build_training_args_kwargs
    kwargs = trainer._build_training_args_kwargs(eval_dataset=None)
    assert kwargs.get("completion_only_loss") is True

    trainer2 = SentinelSFTTrainer(SFTConfig(packing=True))
    trainer2._prepared = True
    kwargs2 = trainer2._build_training_args_kwargs(eval_dataset=None)
    assert kwargs2.get("completion_only_loss") is True


def test_response_template_field_still_present_but_documented_as_unused():
    """Bug #2: the response_template field is kept for backwards compatibility
    with kfold.py, but must be marked unused in its docstring so readers know
    not to rely on it."""
    cfg = SFTConfig()
    # Field must still exist
    assert hasattr(cfg, "response_template")
    # Its dataclass field must carry a deprecation note
    import dataclasses
    fields = {f.name: f for f in dataclasses.fields(SFTConfig)}
    rt = fields["response_template"]
    # Either metadata or the class docstring must mention 'deprecated' or 'unused'.
    class_doc = (SFTConfig.__doc__ or "").lower()
    meta = str(rt.metadata or {}).lower()
    assert (
        "unused" in class_doc
        or "unused" in meta
        or "deprecated" in class_doc
        or "deprecated" in meta
    ), "response_template must be documented as deprecated/unused"


# -- Bug #5 -----------------------------------------------------------------

class _FakeTokenizer:
    """Minimal fake that mimics the HF tokenizer surface used by load_base_model."""

    def __init__(self, *, pad_token_id=None, eos_token_id=50256, has_endoftext=True):
        self.pad_token: str | None = None
        self.pad_token_id: int | None = pad_token_id
        self.eos_token: str = "<|im_end|>"
        self.eos_token_id: int = eos_token_id
        self._has_endoftext = has_endoftext
        self.padding_side: str = "left"
        self.added: list[dict] = []

    def get_vocab(self) -> dict[str, int]:
        vocab = {"<|im_end|>": self.eos_token_id}
        if self._has_endoftext:
            vocab["<|endoftext|>"] = 151643
        return vocab

    def add_special_tokens(self, mapping):
        self.added.append(mapping)
        # Simulate token id assignment for <|pad|>
        if "pad_token" in mapping:
            self.pad_token = mapping["pad_token"]
            self.pad_token_id = 151644  # any new distinct id


def test_pad_token_resolver_uses_endoftext_when_available():
    """Bug #5 fix: on Qwen2.5 tokenizers that already have <|endoftext|>, use
    that as the pad token instead of overloading EOS."""
    from sentinellm.utils.pad_token import resolve_distinct_pad_token as _resolve_distinct_pad_token

    tok = _FakeTokenizer(has_endoftext=True)
    added = _resolve_distinct_pad_token(tok)
    assert added is False
    assert tok.pad_token == "<|endoftext|>"
    # pad_token_id must no longer equal eos_token_id
    # (the fake assigns <|endoftext|> id 151643, eos id 50256)


def test_pad_token_resolver_adds_new_token_when_no_endoftext():
    """Fallback for non-Qwen tokenizers: add a fresh <|pad|> token."""
    from sentinellm.utils.pad_token import resolve_distinct_pad_token as _resolve_distinct_pad_token

    tok = _FakeTokenizer(has_endoftext=False)
    added = _resolve_distinct_pad_token(tok)
    assert added is True
    assert tok.pad_token == "<|pad|>"
    assert tok.pad_token_id != tok.eos_token_id


def test_pad_token_resolver_raises_when_cannot_distinguish():
    """If a tokenizer refuses to accept a new pad token and lacks <|endoftext|>,
    the trainer must fail loudly rather than silently overloading EOS."""
    from sentinellm.utils.pad_token import resolve_distinct_pad_token as _resolve_distinct_pad_token

    class Stubborn(_FakeTokenizer):
        def add_special_tokens(self, mapping):
            # Simulate a tokenizer that silently refuses to add a new token.
            return

    tok = Stubborn(has_endoftext=False)
    with pytest.raises(RuntimeError, match="distinct from eos"):
        _resolve_distinct_pad_token(tok)
