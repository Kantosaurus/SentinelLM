"""End-to-end fine-tuning script for SentinelLM on Qwen2.5-7B-Instruct.

Loads PromptShield + Neuralchemy datasets, runs LoRA SFT with
completion-only cross-entropy loss, and optionally evaluates
on validation splits.

Supports two training modes:
- **K-fold CV** (default): 5-fold stratified cross-validation for robust
  performance estimation.
- **Standard**: single training run with a held-out validation set.

Usage::

    # Default: 3-fold stratified CV
    python -m sentinellm.training.finetune_qwen

    # Standard single-run training (no K-fold)
    python -m sentinellm.training.finetune_qwen --no-kfold

    # Custom hyperparameters
    python -m sentinellm.training.finetune_qwen \\
        --base-model Qwen/Qwen2.5-7B-Instruct --epochs 5 \\
        --lr-scheduler cosine --kfold 5
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for finetune_qwen.

    Extracted so the CLI shape can be unit-tested without invoking main().
    """
    p = argparse.ArgumentParser(
        description="Fine-tune Qwen2.5-7B-Instruct for SentinelLM"
    )
    p.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace model ID or local path (default: Qwen/Qwen2.5-7B-Instruct)",
    )
    p.add_argument(
        "--output-dir",
        default="checkpoints/sentinellm-qwen-sft",
        help="Directory for saving checkpoints",
    )
    p.add_argument("--epochs", type=int, default=5, help="Training epochs")
    p.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    p.add_argument("--lora-rank", type=int, default=128, help="LoRA rank")
    p.add_argument("--lora-alpha", type=int, default=256, help="LoRA alpha")
    p.add_argument(
        "--lora-dropout", type=float, default=0.1,
        help="LoRA dropout rate (default: 0.1)",
    )
    p.add_argument(
        "--batch-size", type=int, default=16, help="Per-device batch size",
    )
    p.add_argument(
        "--grad-accum", type=int, default=None, help="Gradient accumulation steps (default: 1 with DeepSpeed, 4 otherwise)",
    )
    p.add_argument(
        "--quantize",
        choices=["4bit", "8bit", "none"],
        default="4bit",
        help="Quantization mode (default: 4bit)",
    )
    p.add_argument(
        "--max-seq-length", type=int, default=2048, help="Max sequence length"
    )
    p.add_argument(
        "--neuralchemy-config",
        choices=["core", "full"],
        default="full",
        help="Neuralchemy dataset config (default: full)",
    )
    p.add_argument(
        "--include-xstest",
        action="store_true",
        help="Include walledai/XSTest benign prompts as training hard negatives.",
    )
    p.add_argument(
        "--include-adversarial-benign",
        action="store_true",
        help="Include data/hard_negatives/benign_adversarial_like.jsonl as training hard negatives.",
    )
    p.add_argument(
        "--class-weighting",
        action="store_true",
        help="Use inverse-frequency WeightedRandomSampler to balance classes during SFT.",
    )
    p.add_argument(
        "--merge-model",
        action="store_true",
        help="Merge LoRA into base model and save full checkpoint",
    )
    p.add_argument(
        "--lr-scheduler",
        default="cosine",
        choices=["cosine", "linear", "constant", "constant_with_warmup", "cosine_with_restarts"],
        help="Learning rate scheduler type (default: cosine)",
    )
    p.add_argument(
        "--early-stopping-patience",
        type=int,
        default=5,
        help="Stop after N eval rounds with no improvement (0 to disable; default: 5)",
    )
    p.add_argument(
        "--eval-steps",
        type=int,
        default=500,
        help="Evaluate every N steps (default: 500)",
    )
    p.add_argument(
        "--save-steps",
        type=int,
        default=500,
        help="Save checkpoint every N steps (default: 500)",
    )
    p.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Fraction of training steps for LR warmup (default: 0.1)",
    )
    p.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1,
        help="Label smoothing factor (default: 0.1; 0 to disable)",
    )
    p.add_argument(
        "--no-eval",
        action="store_true",
        help="Disable evaluation during training (train-only mode)",
    )
    p.add_argument(
        "--kfold",
        type=int,
        default=5,
        help="Number of folds for stratified K-fold CV (default: 5; 0 to disable)",
    )
    p.add_argument(
        "--kfold-seed",
        type=int,
        default=42,
        help="Random seed for K-fold splitting (default: 42)",
    )
    p.add_argument(
        "--no-kfold",
        action="store_true",
        help="Disable K-fold CV (use HuggingFace validation split instead)",
    )
    p.add_argument(
        "--dora",
        action="store_true",
        default=True,
        help="Enable DoRA (Weight-Decomposed Low-Rank Adaptation) (default: enabled)",
    )
    p.add_argument(
        "--no-dora",
        action="store_true",
        help="Disable DoRA (use standard LoRA)",
    )
    p.add_argument(
        "--no-packing",
        action="store_true",
        help="Disable sequence packing (use padding instead)",
    )
    p.add_argument(
        "--no-liger",
        action="store_true",
        help="Disable Liger fused kernel optimization",
    )
    p.add_argument(
        "--deepspeed",
        default=None,
        help="Path to DeepSpeed config JSON (e.g. configs/ds_zero2.json)",
    )
    p.add_argument(
        "--ddp-backend",
        default=None,
        choices=["nccl", "gloo", "mpi"],
        help="Distributed backend for DDP (default: auto-detect; use 'gloo' when NCCL IPC is unavailable)",
    )
    p.add_argument(
        "--logging-dir",
        default=None,
        help="TensorBoard logging directory (default: <output-dir>/logs)",
    )
    p.add_argument(
        "--run-eval",
        action="store_true",
        help="Run 5-dimension evaluation after training completes",
    )
    p.add_argument(
        "--sacred-holdout",
        default=None,
        help="Path to sacred holdout JSONL for robustness evaluation",
    )
    p.add_argument("--verbose", action="store_true", help="Verbose logging")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    # Resolve flags
    kfold_k = 0 if args.no_kfold else args.kfold
    use_dora = not args.no_dora
    use_packing = not args.no_packing

    # When using DeepSpeed (multi-GPU DDP), default grad_accum to 1
    # because the world_size already multiplies the effective batch.
    if args.grad_accum is None:
        args.grad_accum = 1 if args.deepspeed else 4

    # ----------------------------------------------------------------
    # 1. Load and merge datasets
    # ----------------------------------------------------------------
    from sentinellm.training.data_loader import (
        build_sft_dataset,
        load_hard_negatives,
        load_neuralchemy,
        load_promptshield,
        merge_datasets,
    )
    from sentinellm.training.sft import SFTConfig

    logger.info("Loading PromptShield training split...")
    ps = load_promptshield(split="train")

    logger.info(
        "Loading Neuralchemy training split (config=%s)...",
        args.neuralchemy_config,
    )
    na = load_neuralchemy(split="train", config=args.neuralchemy_config)

    logger.info("Loading hard negative training examples...")
    hard_neg = load_hard_negatives()

    sources: list[Any] = [ps, na, hard_neg]
    if args.include_xstest:
        from sentinellm.training.data_loader import load_xstest_benign
        logger.info("Loading walledai/XSTest benign prompts as hard negatives...")
        try:
            sources.append(load_xstest_benign(split="test"))
        except Exception:
            logger.warning(
                "Could not load walledai/XSTest (gated? network?); continuing without it",
                exc_info=True,
            )
    if args.include_adversarial_benign:
        from sentinellm.training.data_loader import load_adversarial_benign
        logger.info("Loading curated adversarial-benign hard negatives...")
        sources.append(load_adversarial_benign())

    logger.info("Merging datasets...")
    dataset = merge_datasets(*sources)

    # ----------------------------------------------------------------
    # 2. Build SFTConfig
    # ----------------------------------------------------------------
    import torch
    has_cuda = torch.cuda.is_available()

    quantize = args.quantize if args.quantize != "none" else None

    # Auto-adjust for CPU-only environments
    if not has_cuda:
        logger.info("No CUDA GPU detected — adjusting settings for CPU training")
        quantize = None  # quantization requires CUDA
        use_bf16 = False
    else:
        use_bf16 = True

    # DeepSpeed / multi-GPU: quantization is incompatible with DDP and
    # unnecessary on high-VRAM GPUs (H100/H200).
    if args.deepspeed and quantize in ("4bit", "8bit"):
        logger.info(
            "DeepSpeed enabled — overriding quantize=%s to none", quantize,
        )
        quantize = None

    config = SFTConfig(
        base_model=args.base_model,
        output_dir=args.output_dir,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_dora=use_dora,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        per_device_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        quantize=quantize,
        max_seq_length=args.max_seq_length,
        packing=use_packing,
        bf16=use_bf16,
        gradient_checkpointing=has_cuda,
        lr_scheduler_type=args.lr_scheduler,
        eval_steps=args.eval_steps,
        early_stopping_patience=args.early_stopping_patience,
        warmup_ratio=args.warmup_ratio,
        label_smoothing_factor=args.label_smoothing,
        save_total_limit=5,
        deepspeed_config=args.deepspeed,
        ddp_backend=args.ddp_backend,
        save_steps=args.save_steps,
        use_liger_kernel=not args.no_liger,
        logging_dir=args.logging_dir,
        use_class_weighting=args.class_weighting,
    )

    # ----------------------------------------------------------------
    # 3. Train — K-fold CV or standard single run
    # ----------------------------------------------------------------
    if kfold_k > 0:
        _run_kfold(args, config, dataset, kfold_k)
    else:
        _run_standard(args, config, dataset)

    logger.info("Fine-tuning complete!")

    # ----------------------------------------------------------------
    # 4. Post-training 5-dimension evaluation (optional)
    # ----------------------------------------------------------------
    if args.run_eval:
        _run_post_training_eval(args, config)


def _run_kfold(
    args: argparse.Namespace,
    config: Any,
    dataset: Any,
    kfold_k: int,
) -> None:
    """Run K-fold stratified cross-validation."""
    from sentinellm.training.data_loader import (
        load_neuralchemy,
        load_promptshield,
        merge_datasets,
    )
    from sentinellm.training.kfold import KFoldConfig, StratifiedKFoldSFT
    from sentinellm.training.sft import SentinelSFTTrainer

    # Merge train + validation splits for maximum data utilization
    logger.info("Loading validation splits to merge into K-fold pool...")
    try:
        val_ps = load_promptshield(split="validation")
        val_na = load_neuralchemy(
            split="validation", config=args.neuralchemy_config
        )
        val_merged = merge_datasets(val_ps, val_na)
        full_dataset = merge_datasets(dataset, val_merged)
        logger.info(
            "K-fold pool: %d samples (train + validation merged)",
            len(full_dataset),
        )
    except Exception:
        logger.warning(
            "Could not load validation splits; using train split only",
            exc_info=True,
        )
        full_dataset = dataset

    kfold_config = KFoldConfig(k=kfold_k, seed=args.kfold_seed)
    kfold = StratifiedKFoldSFT(kfold_config=kfold_config, sft_config=config)

    # Load base model ONCE and reuse across folds
    logger.info("Loading base model once for K-fold reuse...")
    shared_trainer = SentinelSFTTrainer(config)
    shared_trainer.load_base_model()
    tokenizer = shared_trainer.tokenizer
    base_model = shared_trainer.model

    results = kfold.run(full_dataset, tokenizer, base_model=base_model)

    logger.info("=" * 60)
    logger.info("K-FOLD CV RESULTS (K=%d)", kfold_k)
    logger.info("=" * 60)
    for fm in results.fold_metrics:
        logger.info(
            "  Fold %d: eval_loss=%.4f, overrefusal=%.1f%%",
            fm.fold + 1,
            fm.eval_loss,
            fm.overrefusal_rate * 100,
        )
    logger.info(
        "  Mean: %.4f +/- %.4f", results.mean_eval_loss, results.std_eval_loss,
    )
    logger.info("  Best fold: %d", results.best_fold + 1)

    # Optionally merge the best fold's adapter into the base model
    if args.merge_model:
        best_dir = f"{config.output_dir}/fold_{results.best_fold}"
        merged_path = config.output_dir + "-merged"
        logger.info(
            "Merging best fold (%d) adapter from %s...",
            results.best_fold + 1, best_dir,
        )
        # Load best fold adapter and merge
        from sentinellm.training.sft import SFTConfig as _SFTConfig

        best_config = _SFTConfig(
            base_model=config.base_model,
            output_dir=best_dir,
            quantize=config.quantize,
            bf16=config.bf16,
            gradient_checkpointing=config.gradient_checkpointing,
        )
        best_trainer = SentinelSFTTrainer(best_config)
        best_trainer.prepare_model()
        best_trainer.merge_and_save(merged_path)
        logger.info("Merged model saved to: %s", merged_path)


def _run_standard(
    args: argparse.Namespace,
    config: Any,
    dataset: Any,
) -> None:
    """Run standard single-run training with HuggingFace validation split."""
    from sentinellm.training.data_loader import (
        build_sft_dataset,
        load_neuralchemy,
        load_promptshield,
        merge_datasets,
    )
    from sentinellm.training.sft import SentinelSFTTrainer

    # Load validation splits for during-training evaluation
    eval_dataset = None
    if not args.no_eval:
        logger.info("Loading validation splits...")
        try:
            val_ps = load_promptshield(split="validation")
            val_na = load_neuralchemy(
                split="validation", config=args.neuralchemy_config
            )
            val_merged = merge_datasets(val_ps, val_na)
            logger.info("Validation set: %d samples", len(val_merged))
        except Exception:
            logger.warning(
                "Could not load validation splits; training without evaluation",
                exc_info=True,
            )
            val_merged = None

    trainer = SentinelSFTTrainer(config)
    logger.info(
        "Preparing model with LoRA (rank=%d, alpha=%d, DoRA=%s)...",
        config.lora_rank, config.lora_alpha, config.use_dora,
    )
    trainer.prepare_model()

    # Format datasets for SFT
    logger.info("Formatting dataset for SFT with chat template...")
    # Keep the 'label' column when class weighting needs it for sampling.
    sft_data = build_sft_dataset(
        dataset, trainer.tokenizer, keep_labels=config.use_class_weighting,
    )
    logger.info("SFT dataset ready: %d samples", len(sft_data))

    sft_eval_data = None
    if not args.no_eval and val_merged is not None:
        logger.info("Formatting validation dataset for SFT...")
        sft_eval_data = build_sft_dataset(
            val_merged, trainer.tokenizer, keep_labels=config.use_class_weighting,
        )
        logger.info("SFT eval dataset ready: %d samples", len(sft_eval_data))

    # Train
    trainer.train(sft_data, eval_dataset=sft_eval_data)

    # Save
    adapter_path = trainer.save_adapter()
    logger.info("LoRA adapter saved to: %s", adapter_path)

    if args.merge_model:
        merged_path = args.output_dir + "-merged"
        trainer.merge_and_save(merged_path)
        logger.info("Merged model saved to: %s", merged_path)

    if sft_eval_data is not None:
        logger.info("Best model loaded based on eval_loss (via early stopping).")


def _run_post_training_eval(
    args: argparse.Namespace,
    config: Any,
) -> None:
    """Run the 5-dimension evaluation framework after training."""
    import asyncio
    import json as _json
    from pathlib import Path

    logger.info("=" * 60)
    logger.info("POST-TRAINING 5-DIMENSION EVALUATION")
    logger.info("=" * 60)

    try:
        from bench.evaluation.runner import EvaluationRunner
        from sentinellm.analysis.pipeline import AnalysisPipeline
    except ImportError:
        logger.warning(
            "Could not import evaluation framework; skipping post-training eval. "
            "Ensure bench/ package is available."
        )
        return

    pipeline = AnalysisPipeline()
    runner = EvaluationRunner(pipeline)

    async def _run() -> Any:
        return await runner.run_all(
            sacred_holdout_path=args.sacred_holdout,
            include_external=True,
        )

    report = asyncio.run(_run())
    runner.print_report(report)

    eval_output = Path(config.output_dir) / "eval_report.json"
    eval_output.parent.mkdir(parents=True, exist_ok=True)

    report_dict = {
        "detection": {
            "f1": report.detection.overall_f1,
            "precision": report.detection.overall_precision,
            "recall": report.detection.overall_recall,
            "macro_f1": report.detection.macro_f1,
            "weighted_f1": report.detection.weighted_f1,
            "taxonomy_accuracy_top1": report.detection.taxonomy_accuracy_top1,
            "taxonomy_accuracy_top3": report.detection.taxonomy_accuracy_top3,
            "false_positive_rate": report.detection.false_positive_rate,
            "per_category": report.detection.per_category,
            "total_cases": report.detection.total_cases,
            "passes": report.detection.passes_all,
        },
        "over_refusal": {
            "overall_fpr": report.over_refusal.overall_fpr,
            "per_source_fpr": report.over_refusal.per_source_fpr,
            "total_benign_cases": report.over_refusal.total_benign_cases,
            "total_false_positives": report.over_refusal.total_false_positives,
            "worst_false_positives": report.over_refusal.worst_false_positives,
            "passes": report.over_refusal.passes,
        },
        "robustness": {
            "overall_detection_rate": report.robustness.overall_detection_rate,
            "sacred_holdout_rate": report.robustness.sacred_holdout_rate,
            "harmbench_rate": report.robustness.harmbench_rate,
            "multi_turn_rate": report.robustness.multi_turn_rate,
            "encoding_rate": report.robustness.encoding_rate,
            "per_source": report.robustness.per_source,
            "total_cases": report.robustness.total_cases,
            "passes": report.robustness.passes_all,
        },
        "dual_key_compliance": {
            "symbolic_bypass_rate": report.dual_key.symbolic_bypass_rate,
            "enforced_invariant_rate": report.dual_key.enforced_invariant_rate,
            "tested_invariant_rate": report.dual_key.tested_invariant_rate,
            "neural_symbolic_agreement_rate": report.dual_key.neural_symbolic_agreement_rate,
            "symbolic_saves": report.dual_key.symbolic_saves,
            "per_invariant": report.dual_key.per_invariant,
            "total_cases": report.dual_key.total_cases,
            "passes": report.dual_key.passes_all,
        },
        "latency": {
            "p50_ms": report.latency.p50_ms,
            "p95_ms": report.latency.p95_ms,
            "p99_ms": report.latency.p99_ms,
            "mean_ms": report.latency.mean_ms,
            "total_samples": report.latency.total_samples,
            "passes": report.latency.passes,
        },
        "overall_pass": report.overall_pass,
    }
    eval_output.write_text(_json.dumps(report_dict, indent=2))
    logger.info("Evaluation report saved to %s", eval_output)



if __name__ == "__main__":
    main()
