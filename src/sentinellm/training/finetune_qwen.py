"""End-to-end fine-tuning script for SentinelLM on Qwen2.5-7B-Instruct.

Loads PromptShield + Neuralchemy datasets, runs LoRA SFT with
completion-only cross-entropy loss, and optionally evaluates
on validation splits.

Usage::

    python -m sentinellm.training.finetune_qwen
    python -m sentinellm.training.finetune_qwen \\
        --base-model Qwen/Qwen2.5-7B-Instruct --epochs 3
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
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--lora-rank", type=int, default=64, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=128, help="LoRA alpha")
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Batch size",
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
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    # ----------------------------------------------------------------
    # 1. Load and merge datasets
    # ----------------------------------------------------------------
    from sentinellm.training.data_loader import (
        build_sft_dataset,
        load_neuralchemy,
        load_promptshield,
        merge_datasets,
    )
    from sentinellm.training.sft import SentinelSFTTrainer, SFTConfig

    logger.info("Loading PromptShield training split...")
    ps = load_promptshield(split="train")

    logger.info(
        "Loading Neuralchemy training split (config=%s)...",
        args.neuralchemy_config,
    )
    na = load_neuralchemy(split="train", config=args.neuralchemy_config)

    logger.info("Merging datasets...")
    dataset = merge_datasets(ps, na)

    # ----------------------------------------------------------------
    # 2. Prepare trainer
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
        learning_rate=args.lr,
        num_epochs=args.epochs,
        per_device_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        quantize=quantize,
        max_seq_length=args.max_seq_length,
        bf16=use_bf16,
        gradient_checkpointing=has_cuda,
    )

    trainer = SentinelSFTTrainer(config)
    logger.info(
        "Preparing model with LoRA (rank=%d, alpha=%d)...",
        config.lora_rank, config.lora_alpha,
    )
    trainer.prepare_model()

    # ----------------------------------------------------------------
    # 3. Format dataset for SFT
    # ----------------------------------------------------------------
    logger.info("Formatting dataset for SFT with chat template...")
    sft_data = build_sft_dataset(dataset, trainer.tokenizer)
    logger.info("SFT dataset ready: %d samples", len(sft_data))

    # ----------------------------------------------------------------
    # 4. Train
    # ----------------------------------------------------------------
    trainer.train(sft_data)

    # ----------------------------------------------------------------
    # 5. Save
    # ----------------------------------------------------------------
    adapter_path = trainer.save_adapter()
    logger.info("LoRA adapter saved to: %s", adapter_path)

    if args.merge_model:
        merged_path = args.output_dir + "-merged"
        trainer.merge_and_save(merged_path)
        logger.info("Merged model saved to: %s", merged_path)

    # ----------------------------------------------------------------
    # 6. Quick validation stats
    # ----------------------------------------------------------------
    logger.info("Loading validation splits for quick stats...")
    try:
        val_ps = load_promptshield(split="validation")
        val_na = load_neuralchemy(split="validation", config=args.neuralchemy_config)
        logger.info(
            "Validation set: PromptShield=%d, Neuralchemy=%d",
            len(val_ps),
            len(val_na),
        )
    except Exception:
        logger.warning("Could not load validation splits", exc_info=True)

    logger.info("Fine-tuning complete!")


if __name__ == "__main__":
    main()
