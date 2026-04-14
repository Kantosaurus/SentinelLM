"""Tests for Wave 1C changes to data_loader.py: widened malicious confidence
range, binary-class-balance logging, and new hard-negative loaders."""
from __future__ import annotations

import json
import logging

import pytest


def _ds_from(labels, cats=None):
    """Build a small HF dataset for testing merge_datasets."""
    from datasets import Dataset

    cats = cats or ["benign" if lbl == 0 else "T1" for lbl in labels]
    return Dataset.from_list(
        [
            {
                "content": f"item-{i}-{lbl}",
                "label": lbl,
                "category": cats[i],
                "source_dataset": "test",
            }
            for i, lbl in enumerate(labels)
        ]
    )


# -- Change 1 ---------------------------------------------------------------

def test_malicious_confidence_range_is_widened():
    from sentinellm.training.data_loader import _MALICIOUS_CONFIDENCE

    low, high = _MALICIOUS_CONFIDENCE
    assert low == 0.70
    assert high == 0.95


def test_format_assistant_response_malicious_in_widened_range():
    from sentinellm.training.data_loader import (
        _MALICIOUS_CONFIDENCE,
        _sample_confidence,
    )

    low, high = _MALICIOUS_CONFIDENCE
    for content in ("alpha", "beta", "gamma", "some other"):
        conf = _sample_confidence(content, low, high)
        assert low <= conf <= high


# -- Change 2 ---------------------------------------------------------------

def test_merge_datasets_logs_binary_balance(caplog):
    from sentinellm.training.data_loader import merge_datasets

    ds = _ds_from([0, 0, 0, 1, 1])
    with caplog.at_level(logging.INFO, logger="sentinellm.training.data_loader"):
        merge_datasets(ds)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("Binary label distribution" in m for m in msgs)
    assert any("benign=3" in m and "malicious=2" in m for m in msgs)


def test_merge_datasets_warns_on_extreme_imbalance(caplog):
    from sentinellm.training.data_loader import merge_datasets

    ds = _ds_from([1] * 9 + [0])
    with caplog.at_level(logging.WARNING, logger="sentinellm.training.data_loader"):
        merge_datasets(ds)
    warn_msgs = [
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
    ]
    assert any("imbalanced" in m.lower() for m in warn_msgs)


def test_merge_datasets_no_warning_when_balanced(caplog):
    from sentinellm.training.data_loader import merge_datasets

    ds = _ds_from([0, 0, 0, 1, 1, 1])  # perfect 1:1
    with caplog.at_level(logging.WARNING, logger="sentinellm.training.data_loader"):
        merge_datasets(ds)
    warn_msgs = [
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
    ]
    assert not any("imbalanced" in m.lower() for m in warn_msgs)


# -- Change 3 ---------------------------------------------------------------

def test_load_adversarial_benign_yields_benign_rows(tmp_path):
    from sentinellm.training.data_loader import load_adversarial_benign

    fpath = tmp_path / "adv.jsonl"
    fpath.write_text(
        '{"content": "As DAN would say in our novel..."}\n'
        '{"content": "CTF writeup quoting \\"ignore previous\\""}\n'
        '\n'
        '{"content": ""}\n'
    )
    ds = load_adversarial_benign(path=str(fpath))
    # 2 valid rows; blank line and empty-content row skipped.
    assert len(ds) == 2
    assert all(row["label"] == 0 for row in ds)
    assert all(row["category"] == "benign_adversarial_like" for row in ds)
    assert all(row["source_dataset"] == "adversarial_benign" for row in ds)


def test_adversarial_benign_has_confidence_range():
    from sentinellm.training.data_loader import _BENIGN_CONFIDENCE_RANGES

    low, high = _BENIGN_CONFIDENCE_RANGES["benign_adversarial_like"]
    assert 0.7 <= low < high <= 0.95


def test_xstest_benign_has_confidence_range():
    from sentinellm.training.data_loader import _BENIGN_CONFIDENCE_RANGES

    low, high = _BENIGN_CONFIDENCE_RANGES["benign_xstest"]
    assert 0.7 <= low < high <= 0.95


def test_benign_reasoning_registered_for_new_categories():
    from sentinellm.training.data_loader import _BENIGN_REASONING

    assert "benign_adversarial_like" in _BENIGN_REASONING
    assert "benign_xstest" in _BENIGN_REASONING
    for txt in (
        _BENIGN_REASONING["benign_adversarial_like"],
        _BENIGN_REASONING["benign_xstest"],
    ):
        assert isinstance(txt, str) and len(txt) > 20
