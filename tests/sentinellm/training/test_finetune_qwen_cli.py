"""CLI shape tests for finetune_qwen.py new flags."""
from __future__ import annotations

from sentinellm.training.finetune_qwen import build_parser


def test_parser_include_xstest_flag():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.include_xstest is False
    args = parser.parse_args(["--include-xstest"])
    assert args.include_xstest is True


def test_parser_include_adversarial_benign_flag():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.include_adversarial_benign is False
    args = parser.parse_args(["--include-adversarial-benign"])
    assert args.include_adversarial_benign is True


def test_parser_class_weighting_flag():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.class_weighting is False
    args = parser.parse_args(["--class-weighting"])
    assert args.class_weighting is True


def test_parser_still_accepts_existing_flags():
    parser = build_parser()
    args = parser.parse_args(["--epochs", "3", "--lr", "1e-4"])
    assert args.epochs == 3
    assert args.lr == 1e-4
