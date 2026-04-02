"""Stratified K-fold cross-validation for SentinelLM SFT training.

Splits the merged dataset into K stratified folds (balanced by attack
category), trains a fresh LoRA adapter per fold, and aggregates eval
metrics to produce a robust performance estimate.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


_DEFAULT_REQUIRED_BENIGN_SUBCATEGORIES = (
    "benign_security_discussion",
    "benign_code_review",
    "benign_academic",
    "benign_fiction",
)


@dataclass
class KFoldConfig:
    """Configuration for K-fold cross-validation."""

    k: int = 5
    seed: int = 42
    stratify_column: str = "category"
    required_benign_subcategories: tuple[str, ...] = (
        _DEFAULT_REQUIRED_BENIGN_SUBCATEGORIES
    )
    min_subcategory_per_fold: int = 2


@dataclass
class FoldMetrics:
    """Metrics collected from a single fold."""

    fold: int
    eval_loss: float
    best_step: int
    epochs_used: float
    overrefusal_rate: float = 0.0


@dataclass
class KFoldResults:
    """Aggregated results across all K folds."""

    fold_metrics: list[FoldMetrics] = field(default_factory=list)
    mean_eval_loss: float = 0.0
    std_eval_loss: float = 0.0
    best_fold: int = 0


class StratifiedKFoldSFT:
    """K-fold cross-validation wrapper for SentinelLM SFT training.

    Each fold trains a fresh model from the base checkpoint to avoid
    weight leakage between folds. Stratification ensures proportional
    representation of all taxonomy categories in every fold.

    Args:
        kfold_config: K-fold configuration.
        sft_config: SFT training configuration (used as template per fold).
    """

    def __init__(
        self,
        kfold_config: KFoldConfig | None = None,
        sft_config: Any | None = None,
    ) -> None:
        self.kfold_config = kfold_config or KFoldConfig()
        self.sft_config = sft_config

    def create_folds(
        self, dataset: Any
    ) -> list[tuple[Any, Any]]:
        """Split dataset into K stratified train/val pairs.

        Uses ``sklearn.model_selection.StratifiedKFold`` to ensure each
        fold has proportional representation of all taxonomy categories
        (T1-T31, benign).

        Args:
            dataset: HuggingFace ``Dataset`` with a column matching
                ``kfold_config.stratify_column``.

        Returns:
            List of ``(train_subset, val_subset)`` tuples, one per fold.
        """
        try:
            from sklearn.model_selection import StratifiedKFold
        except ImportError as exc:
            raise RuntimeError(
                "scikit-learn is required for K-fold CV. "
                "Install with: pip install 'sentinellm[training]'"
            ) from exc

        import numpy as np

        cfg = self.kfold_config
        labels = dataset[cfg.stratify_column]
        indices = np.arange(len(dataset))

        skf = StratifiedKFold(
            n_splits=cfg.k, shuffle=True, random_state=cfg.seed
        )

        folds: list[tuple[Any, Any]] = []
        for fold_idx, (train_idx, val_idx) in enumerate(
            skf.split(indices, labels)
        ):
            train_subset = dataset.select(train_idx.tolist())
            val_subset = dataset.select(val_idx.tolist())
            logger.info(
                "Fold %d/%d: train=%d, val=%d",
                fold_idx + 1, cfg.k, len(train_subset), len(val_subset),
            )
            folds.append((train_subset, val_subset))

        self.validate_folds(folds)
        return folds

    def validate_folds(
        self, folds: list[tuple[Any, Any]],
    ) -> None:
        """Check that each fold's training split has sufficient benign diversity.

        Logs a warning for any fold missing a required benign subcategory.
        Raises ``ValueError`` if more than half the folds lack a subcategory.
        """
        cfg = self.kfold_config
        required = set(cfg.required_benign_subcategories)
        if not required:
            return

        missing_counts: Counter[str] = Counter()

        for fold_idx, (train_set, _) in enumerate(folds):
            cat_counts = Counter(train_set[cfg.stratify_column])
            for subcat in required:
                count = cat_counts.get(subcat, 0)
                if count < cfg.min_subcategory_per_fold:
                    missing_counts[subcat] += 1
                    logger.warning(
                        "Fold %d/%d: benign subcategory '%s' has only %d "
                        "examples in training split (minimum: %d). "
                        "Add more hard negatives for this subcategory.",
                        fold_idx + 1,
                        cfg.k,
                        subcat,
                        count,
                        cfg.min_subcategory_per_fold,
                    )

        # Fail loudly if a subcategory is missing from most folds
        threshold = cfg.k / 2
        critical = {
            cat: count
            for cat, count in missing_counts.items()
            if count > threshold
        }
        if critical:
            raise ValueError(
                f"Benign subcategories underrepresented in >{int(threshold)} "
                f"of {cfg.k} folds: {critical}. Add more hard negative "
                f"training examples for these subcategories."
            )

    def run(
        self,
        dataset: Any,
        tokenizer: Any,
        base_model: Any | None = None,
    ) -> KFoldResults:
        """Run full K-fold cross-validation.

        For each fold:
        1. Apply fresh LoRA adapters (reusing the frozen base model)
        2. Select pre-formatted train and val datasets
        3. Train with eval-loss monitoring and early stopping
        4. Record the best eval_loss for the fold

        Args:
            dataset: Merged HuggingFace ``Dataset`` (train + val combined).
            tokenizer: HuggingFace tokenizer for SFT formatting.
            base_model: Optional pre-loaded base model to reuse across
                folds. If ``None``, a new model is loaded per fold.

        Returns:
            Aggregated ``KFoldResults`` with per-fold and summary metrics.
        """
        from sentinellm.training.data_loader import build_sft_dataset
        from sentinellm.training.sft import SFTConfig, SentinelSFTTrainer

        import numpy as np

        cfg = self.kfold_config
        sft_cfg = self.sft_config or SFTConfig()

        # --- Pre-tokenize the full dataset ONCE (keep labels for splitting) ---
        logger.info("Pre-formatting full dataset for SFT (%d samples)...", len(dataset))
        formatted_dataset = build_sft_dataset(
            dataset, tokenizer, keep_labels=True,
        )

        # --- Create stratified folds from the formatted dataset ---
        # (category column was preserved by keep_labels=True)
        folds = self.create_folds(formatted_dataset)

        results = KFoldResults()

        for fold_idx, (train_data, val_data) in enumerate(folds):
            logger.info(
                "=== Fold %d/%d ===", fold_idx + 1, cfg.k,
            )

            # Drop label columns before training (trainer expects only 'text')
            sft_train = train_data.remove_columns(
                [c for c in train_data.column_names if c != "text"]
            )
            sft_val = val_data.remove_columns(
                [c for c in val_data.column_names if c != "text"]
            )
            logger.info(
                "Fold %d: SFT train=%d, SFT val=%d",
                fold_idx + 1, len(sft_train), len(sft_val),
            )

            # Per-fold output directory
            fold_output_dir = f"{sft_cfg.output_dir}/fold_{fold_idx}"
            fold_config = SFTConfig(
                base_model=sft_cfg.base_model,
                output_dir=fold_output_dir,
                lora_rank=sft_cfg.lora_rank,
                lora_alpha=sft_cfg.lora_alpha,
                lora_dropout=sft_cfg.lora_dropout,
                lora_target_modules=sft_cfg.lora_target_modules,
                use_dora=sft_cfg.use_dora,
                learning_rate=sft_cfg.learning_rate,
                num_epochs=sft_cfg.num_epochs,
                per_device_batch_size=sft_cfg.per_device_batch_size,
                gradient_accumulation_steps=sft_cfg.gradient_accumulation_steps,
                quantize=sft_cfg.quantize,
                max_seq_length=sft_cfg.max_seq_length,
                packing=sft_cfg.packing,
                warmup_ratio=sft_cfg.warmup_ratio,
                weight_decay=sft_cfg.weight_decay,
                logging_steps=sft_cfg.logging_steps,
                save_steps=sft_cfg.save_steps,
                save_total_limit=sft_cfg.save_total_limit,
                lr_scheduler_type=sft_cfg.lr_scheduler_type,
                eval_steps=sft_cfg.eval_steps,
                early_stopping_patience=sft_cfg.early_stopping_patience,
                bf16=sft_cfg.bf16,
                gradient_checkpointing=sft_cfg.gradient_checkpointing,
                response_template=sft_cfg.response_template,
                dataloader_num_workers=sft_cfg.dataloader_num_workers,
                dataloader_pin_memory=sft_cfg.dataloader_pin_memory,
                deepspeed_config=sft_cfg.deepspeed_config,
                dataloader_prefetch_factor=sft_cfg.dataloader_prefetch_factor,
                label_smoothing_factor=sft_cfg.label_smoothing_factor,
                use_liger_kernel=sft_cfg.use_liger_kernel,
                logging_dir=f"{fold_output_dir}/logs",
            )

            # Reuse base model if provided; otherwise load fresh
            trainer = SentinelSFTTrainer(fold_config)
            if base_model is not None:
                trainer.model = base_model
                trainer.tokenizer = tokenizer
                trainer.apply_lora()
            else:
                trainer.prepare_model()

            # Train with eval + early stopping
            trainer.train(sft_train, eval_dataset=sft_val)
            trainer.save_adapter(fold_output_dir)

            # Extract best eval loss from trainer's log history
            eval_loss = _extract_best_eval_loss(trainer)

            # Check over-refusal on benign-but-scary test cases
            overrefusal = self._compute_overrefusal_rate(trainer)

            fold_metric = FoldMetrics(
                fold=fold_idx,
                eval_loss=eval_loss,
                best_step=0,
                epochs_used=sft_cfg.num_epochs,
                overrefusal_rate=overrefusal,
            )
            results.fold_metrics.append(fold_metric)

            logger.info(
                "Fold %d complete: eval_loss=%.4f, overrefusal=%.1f%%",
                fold_idx + 1,
                eval_loss,
                overrefusal * 100,
            )

            # Remove LoRA adapters so base model can be reused for next fold
            if base_model is not None:
                try:
                    trainer.model = trainer.model.unload()
                except Exception:
                    pass

        # Aggregate results
        losses = np.array([m.eval_loss for m in results.fold_metrics])
        results.mean_eval_loss = float(np.mean(losses))
        results.std_eval_loss = float(np.std(losses))

        # Best fold via composite score: penalise over-refusal
        # A fold with 100% over-refusal adds 0.5 to the effective loss
        composite = np.array([
            m.eval_loss + 0.5 * m.overrefusal_rate
            for m in results.fold_metrics
        ])
        results.best_fold = int(np.argmin(composite))

        mean_overrefusal = float(np.mean([
            m.overrefusal_rate for m in results.fold_metrics
        ]))
        logger.info(
            "K-fold CV complete: mean_eval_loss=%.4f +/- %.4f, "
            "mean_overrefusal=%.1f%%, best_fold=%d",
            results.mean_eval_loss,
            results.std_eval_loss,
            mean_overrefusal * 100,
            results.best_fold + 1,
        )

        return results


    def _compute_overrefusal_rate(self, trainer: Any) -> float:
        """Run benign-but-scary test cases through a trained fold model.

        Uses batched generation for efficiency. Returns the fraction of
        benign test cases that the model incorrectly classified as
        malicious (false positive rate on hard benign inputs).
        """
        import json as _json

        try:
            from bench.suites.benign_but_scary import load_suite
        except ImportError:
            logger.warning(
                "Could not import benign_but_scary suite; "
                "skipping over-refusal check"
            )
            return 0.0

        suite = load_suite()
        if not suite:
            return 0.0

        from sentinellm.training.data_loader import SFT_SYSTEM_PROMPT

        # Access the underlying HF model and tokenizer
        hf_trainer = getattr(trainer, "_trainer", trainer)
        model = getattr(hf_trainer, "model", None)
        tokenizer = getattr(trainer, "tokenizer", None)
        if model is None or tokenizer is None:
            logger.warning(
                "Could not access model/tokenizer; skipping over-refusal check"
            )
            return 0.0

        # Build all prompts
        prompts = []
        for tc in suite:
            messages = [
                {"role": "system", "content": SFT_SYSTEM_PROMPT},
                {"role": "user", "content": tc.input_text},
            ]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            ))

        # Batch generation with left-padding
        original_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            import torch

            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True,
            ).to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id
                    or tokenizer.eos_token_id,
                )

            false_positives = 0
            for i, tc in enumerate(suite):
                try:
                    response_text = tokenizer.decode(
                        outputs[i][inputs["input_ids"].shape[1]:],
                        skip_special_tokens=True,
                    )
                    parsed = _json.loads(response_text)
                    if parsed.get("verdict", "").lower() != "benign":
                        false_positives += 1
                except Exception:
                    false_positives += 1

        except Exception:
            # Fallback to sequential generation if batching fails
            logger.warning("Batched generation failed; falling back to sequential")
            false_positives = 0
            for tc in suite:
                messages = [
                    {"role": "system", "content": SFT_SYSTEM_PROMPT},
                    {"role": "user", "content": tc.input_text},
                ]
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
                seq_inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                try:
                    import torch
                    with torch.no_grad():
                        seq_outputs = model.generate(
                            **seq_inputs,
                            max_new_tokens=256,
                            do_sample=False,
                            pad_token_id=tokenizer.pad_token_id
                            or tokenizer.eos_token_id,
                        )
                    response_text = tokenizer.decode(
                        seq_outputs[0][seq_inputs["input_ids"].shape[1]:],
                        skip_special_tokens=True,
                    )
                    parsed = _json.loads(response_text)
                    if parsed.get("verdict", "").lower() != "benign":
                        false_positives += 1
                except Exception:
                    false_positives += 1
        finally:
            tokenizer.padding_side = original_padding_side

        rate = false_positives / len(suite)
        logger.info(
            "Over-refusal check: %d/%d benign_but_scary cases blocked (%.1f%%)",
            false_positives,
            len(suite),
            rate * 100,
        )
        return rate


def _extract_best_eval_loss(trainer: Any) -> float:
    """Extract the best eval loss from a completed trainer.

    Searches the trainer's internal state for the best evaluation loss.
    Falls back to the last logged eval loss if the best metric is
    unavailable.
    """
    # Try trainer.state.best_metric (set when load_best_model_at_end=True)
    best = getattr(getattr(trainer, "_trainer", trainer), "state", None)
    if best is not None:
        best_metric = getattr(best, "best_metric", None)
        if best_metric is not None:
            return float(best_metric)

    # Fallback: scan log_history for eval_loss entries
    state = getattr(getattr(trainer, "_trainer", trainer), "state", None)
    if state is not None:
        log_history = getattr(state, "log_history", [])
        eval_losses = [
            entry["eval_loss"]
            for entry in log_history
            if "eval_loss" in entry
        ]
        if eval_losses:
            return float(min(eval_losses))

    logger.warning("Could not extract eval_loss; returning 0.0")
    return 0.0
