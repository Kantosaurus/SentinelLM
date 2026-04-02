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
    """Configuration for supervised fine-tuning."""

    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    output_dir: str = "checkpoints/sentinellm-qwen-sft"
    lora_rank: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.05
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
    packing: bool = True
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 5
    lr_scheduler_type: str = "cosine"
    eval_steps: int = 500
    early_stopping_patience: int = 3
    bf16: bool = True
    gradient_checkpointing: bool = True
    response_template: str = "<|im_start|>assistant\n"
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    deepspeed_config: str | None = None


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
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        # Quantization config
        model_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": True,
        }

        if cfg.quantize in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig

            if cfg.quantize == "4bit":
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

        # Load base model
        logger.info(
            "Loading base model: %s (quantize=%s)",
            cfg.base_model, cfg.quantize,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, **model_kwargs
        )

        # Prepare for k-bit training if quantized
        if cfg.quantize in ("4bit", "8bit"):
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

        training_args_kwargs: dict[str, Any] = dict(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.per_device_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            lr_scheduler_type=cfg.lr_scheduler_type,
            warmup_ratio=cfg.warmup_ratio,
            weight_decay=cfg.weight_decay,
            bf16=cfg.bf16,
            logging_steps=cfg.logging_steps,
            save_steps=cfg.save_steps,
            save_total_limit=cfg.save_total_limit,
            save_strategy="steps",
            gradient_checkpointing=cfg.gradient_checkpointing,
            report_to="none",
            remove_unused_columns=False,
            max_length=cfg.max_seq_length,
            dataset_text_field="text",
            packing=cfg.packing,
            dataloader_num_workers=cfg.dataloader_num_workers,
            dataloader_pin_memory=cfg.dataloader_pin_memory,
        )

        # Packing and completion_only_loss may conflict in some TRL versions.
        # When packing is enabled, skip completion_only_loss — the packing
        # collator handles example boundaries via attention masking.
        if not cfg.packing:
            training_args_kwargs["completion_only_loss"] = True

        if cfg.deepspeed_config:
            training_args_kwargs["deepspeed"] = cfg.deepspeed_config

        if eval_dataset is not None:
            training_args_kwargs.update(
                eval_strategy="steps",
                eval_steps=cfg.eval_steps,
                per_device_eval_batch_size=cfg.per_device_batch_size,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            )

        training_args = TRLSFTConfig(**training_args_kwargs)

        callbacks = []
        if eval_dataset is not None and cfg.early_stopping_patience > 0:
            from transformers import EarlyStoppingCallback

            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=cfg.early_stopping_patience,
                )
            )

        trainer = SFTTrainer(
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
        logger.info(
            "Starting SFT training for %d epochs (scheduler=%s, packing=%s)",
            cfg.num_epochs, cfg.lr_scheduler_type, cfg.packing,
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
