"""CLI entry point for the 5-dimension evaluation framework.

Usage::

    python -m bench.evaluation.run_eval
    python -m bench.evaluation.run_eval --checkpoint checkpoints/sentinellm-qwen-sft
    python -m bench.evaluation.run_eval --use-local-model --base-model Qwen/Qwen2.5-7B-Instruct
    python -m bench.evaluation.run_eval --dimension detection --no-external
"""

from __future__ import annotations

import argparse
import asyncio
import logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run SentinelLM 5-dimension evaluation"
    )
    parser.add_argument(
        "--use-local-model",
        action="store_true",
        help=(
            "Use a locally-loaded HuggingFace model for the neural layers "
            "(semantic + intent). If omitted, only lexical + symbolic layers "
            "are used unless --checkpoint is provided."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to fine-tuned model checkpoint or LoRA adapter. "
        "If not provided, uses the default pipeline (lexical + symbolic only).",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Base model for local backend (default: Qwen/Qwen2.5-7B-Instruct)",
    )
    parser.add_argument(
        "--sft-threshold",
        type=float,
        default=0.5,
        help=(
            "Confidence threshold at which the SFTClassifierAnalyzer blocks. "
            "Only used when --checkpoint is set and --use-pipeline-layers is "
            "not. Calibrate per-checkpoint via "
            "bench.evaluation.sweep_sft_threshold."
        ),
    )
    parser.add_argument(
        "--benign-fastpath",
        action="store_true",
        help=(
            "Enable AnalysisPipeline.fast_path_benign: short-circuit to ALLOW "
            "when lexical sees zero flags and input is short + low-encoding."
        ),
    )
    parser.add_argument(
        "--use-pipeline-layers",
        action="store_true",
        help=(
            "Legacy: route the adapter through SemanticAnalyzer + IntentAnalyzer "
            "instead of SFTClassifierAnalyzer. For ablations only — this path "
            "has the prompt/schema mismatch that inflates FPR."
        ),
    )
    parser.add_argument(
        "--dimension",
        choices=["all", "detection", "over_refusal", "robustness", "dual_key"],
        default="all",
        help="Which dimension(s) to evaluate (default: all)",
    )
    parser.add_argument(
        "--sacred-holdout",
        default=None,
        help="Path to sacred holdout JSONL for robustness evaluation",
    )
    parser.add_argument(
        "--no-external",
        action="store_true",
        help="Skip external HuggingFace datasets (faster, built-in only)",
    )
    parser.add_argument(
        "--quantize",
        choices=["4bit", "8bit", "none"],
        default="4bit",
        help="Quantization for local model (default: 4bit)",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    # Build pipeline
    from sentinellm.analysis.pipeline import AnalysisPipeline

    if args.checkpoint or args.use_local_model:
        from sentinellm.backends.local_model_backend import LocalModelBackend

        quantize = args.quantize if args.quantize != "none" else None
        backend = LocalModelBackend(
            model_name=args.base_model,
            adapter_path=args.checkpoint,
            quantize=quantize,
        )

        if args.checkpoint and not args.use_pipeline_layers:
            # Default path for finetuned adapters: use the training schema
            # via SFTClassifierAnalyzer. The legacy semantic+intent path
            # asks the adapter for a different JSON shape and was part of
            # the reason for the 90% FPR.
            from sentinellm.analysis.layer_sft import SFTClassifierAnalyzer

            sft = SFTClassifierAnalyzer(backend, threshold=args.sft_threshold)
            pipeline = AnalysisPipeline(semantic=sft, intent=None, fast_path_benign=args.benign_fastpath)
        else:
            from sentinellm.analysis.layer2_semantic import SemanticAnalyzer
            from sentinellm.analysis.layer3_intent import IntentAnalyzer

            pipeline = AnalysisPipeline(
                semantic=SemanticAnalyzer(backend),
                intent=IntentAnalyzer(backend),
                fast_path_benign=args.benign_fastpath,
            )
    else:
        pipeline = AnalysisPipeline(fast_path_benign=args.benign_fastpath)

    # Run evaluation
    from bench.evaluation.runner import EvaluationRunner

    runner = EvaluationRunner(pipeline)

    async def _run() -> None:
        if args.dimension == "all":
            report = await runner.run_all(
                sacred_holdout_path=args.sacred_holdout,
                include_external=not args.no_external,
            )
            runner.print_report(report)
        else:
            dim_report = await runner.run_dimension(
                args.dimension,
                sacred_holdout_path=args.sacred_holdout,
            )
            print(dim_report)

    asyncio.run(_run())


if __name__ == "__main__":
    main()
