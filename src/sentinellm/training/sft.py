"""Supervised fine-tuning for SentinelLM using LoRA and completion-only loss.

Fine-tunes Qwen2.5-7B-Instruct (or another causal LM) on the merged
PromptShield + Neuralchemy dataset using QLoRA with cross-entropy loss
computed only on the assistant completion tokens.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class SFTConfig:
    """Configuration for supervised fine-tuning.

    Note: ``response_template`` is unused — TRL's ``completion_only_loss=True``
    now handles loss masking via the chat template. The field is kept for
    backwards compatibility with kfold.py.
    """

    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    output_dir: str = "checkpoints/sentinellm-qwen-sft"
    lora_rank: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.1
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    use_dora: bool = True
    learning_rate: float = 5e-5
    num_epochs: int = 5
    per_device_batch_size: int = 16
    gradient_accumulation_steps: int = 4
    quantize: str | None = "4bit"
    max_seq_length: int = 2048
    # BUGFIX #1: packing now defaults to False. When packing=True, TRL's packing
    # collator block-diagonal masks *attention* but does NOT mask *loss*, so
    # ~85% of the loss signal trained the model to reproduce attack-prompt
    # vocabulary rather than the assistant completion. Defaulting to False
    # ensures completion_only_loss=True is always effective.
    packing: bool = False
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    label_smoothing_factor: float = 0.1
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 5
    lr_scheduler_type: str = "cosine"
    eval_steps: int = 500
    early_stopping_patience: int = 5
    use_class_weighting: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    # Deprecated/unused: kept for backwards compatibility with kfold.py.
    # TRL's completion_only_loss=True now handles loss masking via the chat
    # template and this field is no longer consumed by any collator.
    response_template: str = "<|im_start|>assistant\n"
    dataloader_num_workers: int = 8
    dataloader_pin_memory: bool = True
    dataloader_prefetch_factor: int = 4
    deepspeed_config: str | None = None
    use_liger_kernel: bool = True
    logging_dir: str | None = None
    ddp_backend: str | None = None


# ---------------------------------------------------------------------------
# Tokenizer pad-token helpers
# ---------------------------------------------------------------------------

_QWEN_ENDOFTEXT = "<|endoftext|>"


def _resolve_distinct_pad_token(tokenizer: Any) -> bool:
    """Ensure ``tokenizer.pad_token_id != tokenizer.eos_token_id``.

    When the two ids are equal, TRL's default collator masks the trailing
    EOS out of the training labels (``ignore_index=-100``) and the model
    never learns to emit EOS to stop generating. At inference this shows up
    as runaway generations that overshoot the JSON schema.

    Returns:
        ``True`` if a brand-new ``<|pad|>`` token was added (caller must
        resize model embeddings). ``False`` otherwise.

    Raises:
        RuntimeError: If the tokenizer cannot be made to have a distinct
            pad token (misconfigured / read-only tokenizer).
    """
    need_fix = (
        tokenizer.pad_token is None
        or tokenizer.pad_token_id == tokenizer.eos_token_id
    )
    added_new = False
    if need_fix:
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        if _QWEN_ENDOFTEXT in vocab:
            tokenizer.pad_token = _QWEN_ENDOFTEXT
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
            added_new = True
    # After our fix attempt, verify we actually succeeded. Check both the
    # id-equality case AND the case where pad_token is still unset (the
    # tokenizer silently refused to add the token).
    if tokenizer.pad_token is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise RuntimeError(
            "Unable to set a pad_token distinct from eos_token. "
            "Training would mask EOS out of labels and the model would "
            "never learn to stop. Check your tokenizer configuration."
        )
    return added_new


def compute_inverse_frequency_weights(labels: list[int]) -> list[float]:
    """Per-sample sampling weights ~ 1 / freq(label).

    Consumed by a ``WeightedRandomSampler`` so the minority class gets
    oversampled each epoch without changing the dataset on disk. Balanced
    labels produce equal weights; a 4:1 imbalance produces weights ~4x
    for the minority class.
    """
    from collections import Counter

    if not labels:
        return []
    counts = Counter(labels)
    total = len(labels)
    num_classes = max(1, len(counts))
    return [total / (num_classes * counts[lbl]) for lbl in labels]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class SentinelSFTTrainer:
    """LoRA SFT trainer with completion-only cross-entropy loss.

    Args:
        config: Training configuration. Uses defaults matching the
            SentinelLM research proposal if not provided.
    """

    def __init__(self, config: SFTConfig | None = None) -> None:
        self.config = config or SFTConfig()
        self.model: Any = None
        self.tokenizer: Any = None
        self._prepared = False
        self._pad_token_was_added = False

    def load_base_model(self) -> None:
        """Load base model with quantization (without LoRA).

        Call this once, then call :meth:`apply_lora` to add adapters.
        This separation allows reusing the same frozen base across
        K-fold runs.
        """
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "torch and transformers are required for training. "
                "Install with: pip install 'sentinellm[llm]'"
            ) from exc

        cfg = self.config
        distributed = cfg.deepspeed_config is not None

        # Compatibility shim: torch < 2.1 lacks nn.Module.set_submodule,
        # which newer transformers bitsandbytes integration requires.
        if not hasattr(torch.nn.Module, "set_submodule"):

            def _set_submodule(self_mod: torch.nn.Module, target: str, module: torch.nn.Module) -> None:
                atoms = target.split(".")
                mod = self_mod
                for item in atoms[:-1]:
                    mod = getattr(mod, item)
                setattr(mod, atoms[-1], module)

            torch.nn.Module.set_submodule = _set_submodule  # type: ignore[attr-defined]

        # Load tokenizer
        logger.info("Loading tokenizer: %s", cfg.base_model)
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.base_model, trust_remote_code=True
        )
        # BUGFIX #5: Use a pad token distinct from EOS. When pad == eos,
        # TRL's collator masks pad_token_id to -100 in labels, which
        # inadvertently masks the trailing EOS — the model never learns
        # to emit EOS and stop generating.
        self._pad_token_was_added = _resolve_distinct_pad_token(self.tokenizer)
        self.tokenizer.padding_side = "right"

        # Quantization config
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }

        # device_map="auto" is incompatible with DeepSpeed / DDP — each
        # process must own a full replica on its local GPU.  Only use it
        # for single-GPU / model-parallel inference.
        if not distributed:
            model_kwargs["device_map"] = "auto"

        # Skip quantization when running distributed — H200-class GPUs
        # have ample VRAM and quantization is incompatible with DDP.
        effective_quantize = cfg.quantize
        if distributed and cfg.quantize in ("4bit", "8bit"):
            logger.info(
                "DeepSpeed enabled — disabling %s quantization "
                "(incompatible with DDP; unnecessary with high-VRAM GPUs)",
                cfg.quantize,
            )
            effective_quantize = None

        if effective_quantize in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig

            if effective_quantize == "4bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
            else:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                )

        if cfg.bf16:
            model_kwargs["torch_dtype"] = torch.bfloat16

        # Flash Attention 2 — free speedup on Ampere+ GPUs (A100, H100, H200)
        if torch.cuda.is_available():
            try:
                import flash_attn  # noqa: F401
                model_kwargs["attn_implementation"] = "flash_attention_2"
                logger.info("Flash Attention 2 enabled")
            except ImportError:
                logger.info(
                    "flash-attn not installed; using default attention. "
                    "Install with: pip install flash-attn"
                )

        # Apply Liger fused kernels (RMSNorm, SwiGLU, CrossEntropy, RoPE).
        # Patches the model class globally — must happen before from_pretrained
        # so the model is constructed with fused modules from the start.
        if cfg.use_liger_kernel:
            try:
                from liger_kernel.transformers import apply_liger_kernel_to_qwen2
                apply_liger_kernel_to_qwen2()
                logger.info("Liger kernel applied: fused RMSNorm, SwiGLU, CrossEntropy, RoPE")
            except ImportError:
                logger.info(
                    "liger-kernel not installed; skipping fused kernel optimization. "
                    "Install with: pip install liger-kernel"
                )
            except Exception:
                logger.warning("Failed to apply Liger kernel; continuing without it", exc_info=True)

        # Load base model
        logger.info(
            "Loading base model: %s (quantize=%s, distributed=%s)",
            cfg.base_model, effective_quantize, distributed,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, **model_kwargs
        )
        self.model.config.use_cache = False

        # If we had to add a fresh <|pad|> token, resize the model's input
        # embeddings so the embedding matrix has a row for it.
        if self._pad_token_was_added:
            self.model.resize_token_embeddings(len(self.tokenizer))
            logger.info("Added <|pad|> special token; resized embeddings")

        # Prepare for k-bit training if quantized
        if effective_quantize in ("4bit", "8bit"):
            from peft import prepare_model_for_kbit_training

            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=cfg.gradient_checkpointing,
            )

    def apply_lora(self) -> None:
        """Apply fresh LoRA adapters to the loaded base model.

        Can be called multiple times (e.g. per K-fold) after removing
        previous adapters. Requires :meth:`load_base_model` first.
        """
        if self.model is None:
            raise RuntimeError("Call load_base_model() before apply_lora().")

        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise RuntimeError(
                "peft is required for LoRA training. "
                "Install with: pip install 'sentinellm[training]'"
            ) from exc

        cfg = self.config

        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            bias="none",
            task_type="CAUSAL_LM",
            use_dora=cfg.use_dora,
        )
        self.model = get_peft_model(self.model, lora_config)

        trainable, total = self.model.get_nb_trainable_parameters()
        logger.info(
            "LoRA applied (DoRA=%s) — trainable: %d / %d (%.2f%%)",
            cfg.use_dora,
            trainable,
            total,
            100.0 * trainable / total,
        )
        self._prepared = True

    def prepare_model(self) -> None:
        """Load base model with quantization and apply LoRA adapters.

        Convenience method that calls :meth:`load_base_model` then
        :meth:`apply_lora`. For K-fold training, prefer calling them
        separately to reuse the base model across folds.
        """
        self.load_base_model()
        self.apply_lora()

    def _build_training_args_kwargs(self, eval_dataset: Any | None) -> dict[str, Any]:
        """Build the kwargs dict passed to TRL's SFTConfig.

        Extracted so unit tests can verify the resulting config without
        actually instantiating a trainer.
        """
        cfg = self.config
        distributed = cfg.deepspeed_config is not None

        training_args_kwargs: dict[str, Any] = dict(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.per_device_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            lr_scheduler_type=cfg.lr_scheduler_type,
            warmup_ratio=cfg.warmup_ratio,
            weight_decay=cfg.weight_decay,
            label_smoothing_factor=cfg.label_smoothing_factor,
            bf16=cfg.bf16,
            logging_steps=cfg.logging_steps,
            save_steps=cfg.save_steps,
            save_total_limit=cfg.save_total_limit,
            save_strategy="steps",
            gradient_checkpointing=cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to=["tensorboard"],
            logging_dir=cfg.logging_dir or f"{cfg.output_dir}/logs",
            remove_unused_columns=False,
            max_length=cfg.max_seq_length,
            dataset_text_field="text",
            packing=cfg.packing,
            dataloader_num_workers=cfg.dataloader_num_workers,
            dataloader_pin_memory=cfg.dataloader_pin_memory,
            dataloader_prefetch_factor=cfg.dataloader_prefetch_factor,
            # BUGFIX #1: always mask loss to the assistant completion. Previously
            # this was gated behind `if not cfg.packing:` which silently turned
            # completion-only loss off in the default (packing=True) run, so
            # the model was trained to reproduce the attack prompts themselves.
            completion_only_loss=True,
        )

        if cfg.deepspeed_config:
            training_args_kwargs["deepspeed"] = cfg.deepspeed_config

        if distributed:
            training_args_kwargs["ddp_find_unused_parameters"] = False
            training_args_kwargs["dataloader_drop_last"] = True
            training_args_kwargs["torch_compile"] = True
            training_args_kwargs["bf16_full_eval"] = True
            if cfg.ddp_backend:
                training_args_kwargs["ddp_backend"] = cfg.ddp_backend

        if eval_dataset is not None:
            training_args_kwargs.update(
                eval_strategy="steps",
                eval_steps=cfg.eval_steps,
                per_device_eval_batch_size=cfg.per_device_batch_size,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            )

        return training_args_kwargs

    def train(self, dataset: Any, eval_dataset: Any | None = None) -> None:
        """Run supervised fine-tuning with completion-only loss.

        Args:
            dataset: HuggingFace ``Dataset`` with a ``text`` column
                produced by :func:`build_sft_dataset`.
            eval_dataset: Optional evaluation dataset (same format).
                Enables eval-loss monitoring and early stopping.
        """
        if not self._prepared:
            raise RuntimeError("Call prepare_model() before train().")

        try:
            from trl import SFTConfig as TRLSFTConfig, SFTTrainer
        except ImportError as exc:
            raise RuntimeError(
                "trl and transformers are required for training. "
                "Install with: pip install 'sentinellm[training]'"
            ) from exc

        cfg = self.config

        training_args_kwargs = self._build_training_args_kwargs(eval_dataset)
        training_args = TRLSFTConfig(**training_args_kwargs)

        sampler = None
        if cfg.use_class_weighting:
            label_col = None
            if hasattr(dataset, "column_names") and "label" in dataset.column_names:
                label_col = list(dataset["label"])
            if not label_col:
                logger.warning(
                    "use_class_weighting=True but dataset has no 'label' "
                    "column; weighting disabled for this run."
                )
            else:
                import torch as _torch
                from torch.utils.data import WeightedRandomSampler

                weights = compute_inverse_frequency_weights(label_col)
                sampler = WeightedRandomSampler(
                    weights=_torch.tensor(weights, dtype=_torch.double),
                    num_samples=len(weights),
                    replacement=True,
                )
                logger.info(
                    "Class weighting enabled: %d samples, %d distinct labels",
                    len(weights), len(set(label_col)),
                )

        callbacks = []

        # JSONL metrics logger — captures every log/eval entry for plotting
        from sentinellm.training.callbacks import MetricsLoggerCallback

        metrics_path = Path(cfg.output_dir) / "metrics.jsonl"
        callbacks.append(MetricsLoggerCallback(metrics_path))

        if eval_dataset is not None and cfg.early_stopping_patience > 0:
            from transformers import EarlyStoppingCallback

            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=cfg.early_stopping_patience,
                )
            )

        if sampler is not None:
            _sampler = sampler

            class _WeightedSFTTrainer(SFTTrainer):  # type: ignore[misc, valid-type]
                def _get_train_sampler(self, *_args, **_kwargs):  # type: ignore[override]
                    return _sampler

            trainer_cls = _WeightedSFTTrainer
        else:
            trainer_cls = SFTTrainer

        trainer = trainer_cls(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
            callbacks=callbacks if callbacks else None,
        )

        if eval_dataset is not None:
            logger.info(
                "Evaluation enabled: eval every %d steps, early stopping patience=%d",
                cfg.eval_steps, cfg.early_stopping_patience,
            )
        # Log effective batch size (accounts for multi-GPU world size)
        import torch
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        effective_batch = (
            cfg.per_device_batch_size
            * cfg.gradient_accumulation_steps
            * world_size
        )
        logger.info(
            "Starting SFT training for %d epochs (scheduler=%s, packing=%s, "
            "effective_batch=%d [%d x %d x %d GPUs])",
            cfg.num_epochs, cfg.lr_scheduler_type, cfg.packing,
            effective_batch, cfg.per_device_batch_size,
            cfg.gradient_accumulation_steps, world_size,
        )
        trainer.train()
        logger.info("Training complete.")

    def save_adapter(self, path: str | None = None) -> str:
        """Save only the LoRA adapter weights.

        Args:
            path: Directory to save to. Defaults to ``config.output_dir``.

        Returns:
            The path where the adapter was saved.
        """
        if not self._prepared or self.model is None:
            raise RuntimeError(
                "No model to save. "
                "Call prepare_model() + train() first."
            )

        save_path = path or self.config.output_dir
        Path(save_path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info("LoRA adapter saved to %s", save_path)
        return save_path

    def merge_and_save(self, path: str) -> str:
        """Merge LoRA weights into base model and save the full checkpoint.

        Args:
            path: Directory to save the merged model.

        Returns:
            The path where the merged model was saved.
        """
        if not self._prepared or self.model is None:
            raise RuntimeError(
                "No model to merge. "
                "Call prepare_model() + train() first."
            )

        Path(path).mkdir(parents=True, exist_ok=True)
        merged = self.model.merge_and_unload()
        merged.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        logger.info("Merged model saved to %s", path)
        return path
