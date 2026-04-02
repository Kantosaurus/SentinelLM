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

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen2.5-7B-Instruct for SentinelLM"
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace model ID or local path (default: Qwen/Qwen2.5-7B-Instruct)",
    )
    parser.add_argument(
        "--output-dir",
        default="checkpoints/sentinellm-qwen-sft",
        help="Directory for saving checkpoints",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--lora-rank", type=int, default=128, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=256, help="LoRA alpha")
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Per-device batch size",
    )
    parser.add_argument(
        "--grad-accum", type=int, default=4, help="Grad accum",
    )
    parser.add_argument(
        "--quantize",
        choices=["4bit", "8bit", "none"],
        default="4bit",
        help="Quantization mode (default: 4bit)",
    )
    parser.add_argument(
        "--max-seq-length", type=int, default=2048, help="Max sequence length"
    )
    parser.add_argument(
        "--neuralchemy-config",
        choices=["core", "full"],
        default="full",
        help="Neuralchemy dataset config (default: full)",
    )
    parser.add_argument(
        "--merge-model",
        action="store_true",
        help="Merge LoRA into base model and save full checkpoint",
    )
    parser.add_argument(
        "--lr-scheduler",
        default="cosine",
        choices=["cosine", "linear", "constant", "constant_with_warmup"],
        help="Learning rate scheduler type (default: cosine)",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=3,
        help="Stop after N eval rounds with no improvement (0 to disable; default: 3)",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=500,
        help="Evaluate every N steps (default: 500)",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Fraction of training steps for LR warmup (default: 0.1)",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Disable evaluation during training (train-only mode)",
    )
    parser.add_argument(
        "--kfold",
        type=int,
        default=5,
        help="Number of folds for stratified K-fold CV (default: 5; 0 to disable)",
    )
    parser.add_argument(
        "--kfold-seed",
        type=int,
        default=42,
        help="Random seed for K-fold splitting (default: 42)",
    )
    parser.add_argument(
        "--no-kfold",
        action="store_true",
        help="Disable K-fold CV (use HuggingFace validation split instead)",
    )
    parser.add_argument(
        "--dora",
        action="store_true",
        default=True,
        help="Enable DoRA (Weight-Decomposed Low-Rank Adaptation) (default: enabled)",
    )
    parser.add_argument(
        "--no-dora",
        action="store_true",
        help="Disable DoRA (use standard LoRA)",
    )
    parser.add_argument(
        "--no-packing",
        action="store_true",
        help="Disable sequence packing (use padding instead)",
    )
    parser.add_argument(
        "--deepspeed",
        default=None,
        help="Path to DeepSpeed config JSON (e.g. configs/ds_zero2.json)",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    # Resolve flags
    kfold_k = 0 if args.no_kfold else args.kfold
    use_dora = not args.no_dora
    use_packing = not args.no_packing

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

    logger.info("Merging datasets...")
    dataset = merge_datasets(ps, na, hard_neg)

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

    config = SFTConfig(
        base_model=args.base_model,
        output_dir=args.output_dir,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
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
        save_total_limit=5,
        deepspeed_config=args.deepspeed,
    )

    # ----------------------------------------------------------------
    # 3. Train — K-fold CV or standard single run
    # ----------------------------------------------------------------
    if kfold_k > 0:
        _run_kfold(args, config, dataset, kfold_k)
    else:
        _run_standard(args, config, dataset)

    logger.info("Fine-tuning complete!")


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
    sft_data = build_sft_dataset(dataset, trainer.tokenizer)
    logger.info("SFT dataset ready: %d samples", len(sft_data))

    sft_eval_data = None
    if not args.no_eval and val_merged is not None:
        logger.info("Formatting validation dataset for SFT...")
        sft_eval_data = build_sft_dataset(val_merged, trainer.tokenizer)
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


# Type alias for function signatures
from typing import Any


if __name__ == "__main__":
    main()
