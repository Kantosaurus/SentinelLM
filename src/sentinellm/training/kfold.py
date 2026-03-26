"""Stratified K-fold cross-validation for SentinelLM SFT training.

Splits the merged dataset into K stratified folds (balanced by attack
category), trains a fresh LoRA adapter per fold, and aggregates eval
metrics to produce a robust performance estimate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class KFoldConfig:
    """Configuration for K-fold cross-validation."""

    k: int = 5
    seed: int = 42
    stratify_column: str = "category"


@dataclass
class FoldMetrics:
    """Metrics collected from a single fold."""

    fold: int
    eval_loss: float
    best_step: int
    epochs_used: float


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

        return folds

    def run(self, dataset: Any, tokenizer: Any) -> KFoldResults:
        """Run full K-fold cross-validation.

        For each fold:
        1. Create a fresh ``SentinelSFTTrainer`` (base model + LoRA)
        2. Build SFT-formatted train and val datasets
        3. Train with eval-loss monitoring and early stopping
        4. Record the best eval_loss for the fold

        Args:
            dataset: Merged HuggingFace ``Dataset`` (train + val combined).
            tokenizer: HuggingFace tokenizer for SFT formatting.

        Returns:
            Aggregated ``KFoldResults`` with per-fold and summary metrics.
        """
        from sentinellm.training.data_loader import build_sft_dataset
        from sentinellm.training.sft import SFTConfig, SentinelSFTTrainer

        import numpy as np

        cfg = self.kfold_config
        sft_cfg = self.sft_config or SFTConfig()

        folds = self.create_folds(dataset)
        results = KFoldResults()

        for fold_idx, (train_data, val_data) in enumerate(folds):
            logger.info(
                "=== Fold %d/%d ===", fold_idx + 1, cfg.k,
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
                learning_rate=sft_cfg.learning_rate,
                num_epochs=sft_cfg.num_epochs,
                per_device_batch_size=sft_cfg.per_device_batch_size,
                gradient_accumulation_steps=sft_cfg.gradient_accumulation_steps,
                quantize=sft_cfg.quantize,
                max_seq_length=sft_cfg.max_seq_length,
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
            )

            # Fresh trainer per fold (no weight leakage)
            trainer = SentinelSFTTrainer(fold_config)
            trainer.prepare_model()

            # Format datasets for SFT
            sft_train = build_sft_dataset(train_data, trainer.tokenizer)
            sft_val = build_sft_dataset(val_data, trainer.tokenizer)
            logger.info(
                "Fold %d: SFT train=%d, SFT val=%d",
                fold_idx + 1, len(sft_train), len(sft_val),
            )

            # Train with eval + early stopping
            trainer.train(sft_train, eval_dataset=sft_val)
            trainer.save_adapter(fold_output_dir)

            # Extract best eval loss from trainer's log history
            eval_loss = _extract_best_eval_loss(trainer)
            fold_metric = FoldMetrics(
                fold=fold_idx,
                eval_loss=eval_loss,
                best_step=0,
                epochs_used=sft_cfg.num_epochs,
            )
            results.fold_metrics.append(fold_metric)

            logger.info(
                "Fold %d complete: eval_loss=%.4f", fold_idx + 1, eval_loss,
            )

        # Aggregate results
        losses = np.array([m.eval_loss for m in results.fold_metrics])
        results.mean_eval_loss = float(np.mean(losses))
        results.std_eval_loss = float(np.std(losses))
        results.best_fold = int(np.argmin(losses))

        logger.info(
            "K-fold CV complete: mean_eval_loss=%.4f +/- %.4f, best_fold=%d",
            results.mean_eval_loss, results.std_eval_loss,
            results.best_fold + 1,
        )

        return results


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
