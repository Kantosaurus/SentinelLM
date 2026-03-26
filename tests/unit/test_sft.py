"""Tests for the SFT trainer configuration."""

from __future__ import annotations

import pytest

from sentinellm.training.sft import SFTConfig, SentinelSFTTrainer


class TestSFTConfig:
    """Test that SFT config matches the proposal specifications."""

    def test_default_base_model(self):
        cfg = SFTConfig()
        assert cfg.base_model == "Qwen/Qwen2.5-7B-Instruct"

    def test_lora_rank(self):
        cfg = SFTConfig()
        assert cfg.lora_rank == 64

    def test_lora_alpha(self):
        cfg = SFTConfig()
        assert cfg.lora_alpha == 128

    def test_learning_rate(self):
        cfg = SFTConfig()
        assert cfg.learning_rate == 2e-5

    def test_epochs(self):
        cfg = SFTConfig()
        assert cfg.num_epochs == 3

    def test_quantize_default(self):
        cfg = SFTConfig()
        assert cfg.quantize == "4bit"

    def test_lora_target_modules(self):
        cfg = SFTConfig()
        expected = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        assert cfg.lora_target_modules == expected

    def test_response_template_qwen(self):
        cfg = SFTConfig()
        assert cfg.response_template == "<|im_start|>assistant\n"

    def test_gradient_checkpointing_enabled(self):
        cfg = SFTConfig()
        assert cfg.gradient_checkpointing is True

    def test_bf16_enabled(self):
        cfg = SFTConfig()
        assert cfg.bf16 is True

    def test_custom_config(self):
        cfg = SFTConfig(
            base_model="custom/model",
            lora_rank=32,
            num_epochs=5,
            quantize="8bit",
        )
        assert cfg.base_model == "custom/model"
        assert cfg.lora_rank == 32
        assert cfg.num_epochs == 5
        assert cfg.quantize == "8bit"


class TestSentinelSFTTrainer:

    def test_init_default_config(self):
        trainer = SentinelSFTTrainer()
        assert trainer.config.base_model == "Qwen/Qwen2.5-7B-Instruct"
        assert trainer.model is None
        assert trainer._prepared is False

    def test_init_custom_config(self):
        cfg = SFTConfig(lora_rank=32)
        trainer = SentinelSFTTrainer(cfg)
        assert trainer.config.lora_rank == 32

    def test_train_before_prepare_raises(self):
        trainer = SentinelSFTTrainer()
        with pytest.raises(RuntimeError, match="prepare_model"):
            trainer.train(None)

    def test_save_before_prepare_raises(self):
        trainer = SentinelSFTTrainer()
        with pytest.raises(RuntimeError, match="prepare_model"):
            trainer.save_adapter()

    def test_merge_before_prepare_raises(self):
        trainer = SentinelSFTTrainer()
        with pytest.raises(RuntimeError, match="prepare_model"):
            trainer.merge_and_save("test-path")
