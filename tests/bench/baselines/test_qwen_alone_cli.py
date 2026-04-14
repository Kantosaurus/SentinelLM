"""Tests for qwen_alone_eval argparse shape — focus on the --adapter-path flag
added for adapter-vs-base diagnostics."""
from __future__ import annotations

from bench.baselines.qwen_alone_eval import build_parser


def test_parser_accepts_adapter_path():
    parser = build_parser()
    args = parser.parse_args(["--adapter-path", "/tmp/adapter"])
    assert args.adapter_path == "/tmp/adapter"


def test_parser_adapter_path_defaults_none():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.adapter_path is None


def test_parser_still_accepts_base_model():
    parser = build_parser()
    args = parser.parse_args(["--base-model", "Qwen/Qwen2.5-7B-Instruct"])
    assert args.base_model == "Qwen/Qwen2.5-7B-Instruct"
