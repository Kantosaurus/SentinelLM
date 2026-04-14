"""CLI shape tests for run_eval.py. Integration of the actual pipeline is
covered end-to-end elsewhere; this file only asserts argparse behaviour."""
from __future__ import annotations

import argparse
from bench.evaluation.run_eval import build_parser


def test_parser_has_sft_threshold_flag():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.sft_threshold == 0.5
    args2 = parser.parse_args(["--sft-threshold", "0.7"])
    assert args2.sft_threshold == 0.7


def test_parser_has_use_pipeline_layers_flag():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.use_pipeline_layers is False
    args2 = parser.parse_args(["--use-pipeline-layers"])
    assert args2.use_pipeline_layers is True


def test_parser_preserves_existing_flags():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--checkpoint", "/x",
            "--base-model", "Qwen/Qwen2.5-7B-Instruct",
            "--dimension", "detection",
            "--no-external",
            "--quantize", "4bit",
        ]
    )
    assert args.checkpoint == "/x"
    assert args.base_model == "Qwen/Qwen2.5-7B-Instruct"
    assert args.dimension == "detection"
    assert args.no_external is True
    assert args.quantize == "4bit"


def test_parser_has_benign_fastpath_flag():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.benign_fastpath is False
    args2 = parser.parse_args(["--benign-fastpath"])
    assert args2.benign_fastpath is True
