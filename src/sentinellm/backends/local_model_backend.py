"""Local model backend for SentinelLM using HuggingFace transformers.

Supports Qwen2.5-7B-Instruct and other causal LMs with optional
LoRA adapter loading and 4-bit/8-bit quantization via bitsandbytes.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from sentinellm.backends.base import LLMBackend
from sentinellm.core.exceptions import AnalysisError

logger = logging.getLogger(__name__)


class LocalModelBackend(LLMBackend):
    """LLM backend using a locally-loaded HuggingFace model.

    Args:
        model_name: HuggingFace model ID or path to a local checkpoint.
        adapter_path: Optional path to a LoRA adapter directory to load
            on top of the base model via PEFT.
        embedding_model_name: Sentence-transformers model for embeddings.
        quantize: Quantization mode — ``"4bit"``, ``"8bit"``, or ``None``.
        device: Device for inference (``"auto"``, ``"cuda"``, ``"cpu"``).
        max_new_tokens: Default maximum new tokens to generate.
        torch_dtype: Model dtype as string (``"float16"``, ``"bfloat16"``,
            ``"auto"``). Defaults to ``"auto"``.

    Raises:
        AnalysisError: If required packages are not installed or model
            loading fails.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        adapter_path: str | None = None,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        quantize: str | None = "4bit",
        device: str = "auto",
        max_new_tokens: int = 1024,
        torch_dtype: str = "auto",
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise AnalysisError(
                "The 'torch' package is required for LocalModelBackend. "
                "Install it with: pip install 'sentinellm[llm]'"
            ) from exc

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise AnalysisError(
                "The 'transformers' package is required for LocalModelBackend. "
                "Install it with: pip install 'sentinellm[llm]'"
            ) from exc

        self.model_name = model_name
        self.embedding_model_name = embedding_model_name
        self.max_new_tokens = max_new_tokens
        self._closed = False
        self._pad_token_was_added = False

        # Build quantization config
        model_kwargs: dict[str, Any] = {
            "device_map": device,
            "trust_remote_code": True,
        }
        if torch_dtype != "auto":
            dtype_map = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            }
            model_kwargs["torch_dtype"] = dtype_map.get(torch_dtype, "auto")
        else:
            model_kwargs["torch_dtype"] = "auto"

        if quantize in ("4bit", "8bit"):
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise AnalysisError(
                    "BitsAndBytesConfig requires 'bitsandbytes'. "
                    "Install with: pip install bitsandbytes"
                ) from exc

            if quantize == "4bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    llm_int8_enable_fp32_cpu_offload=True,
                )
            else:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_enable_fp32_cpu_offload=True,
                )

        # Load tokenizer and model
        logger.info("Loading tokenizer from %s", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        from sentinellm.utils.pad_token import resolve_distinct_pad_token

        self._pad_token_was_added = resolve_distinct_pad_token(self.tokenizer)

        logger.info("Loading model from %s (quantize=%s)", model_name, quantize)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, **model_kwargs
        )

        # Load LoRA adapter if provided
        if adapter_path is not None:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise AnalysisError(
                    "The 'peft' package is required to load LoRA adapters. "
                    "Install with: pip install peft"
                ) from exc
            logger.info("Loading LoRA adapter from %s", adapter_path)
            self.model = PeftModel.from_pretrained(self.model, adapter_path)

        if getattr(self, "_pad_token_was_added", False):
            # A fresh <|pad|> was added to the tokenizer — resize the model's
            # input embeddings so its embedding matrix has a row for it.
            self.model.resize_token_embeddings(len(self.tokenizer))
            logger.info("Added <|pad|> special token; resized embeddings")

        self.model.eval()

        # Lazy-load embedding model
        self._embedding_model: Any = None

    def _get_embedding_model(self) -> Any:
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise AnalysisError(
                    "The 'sentence-transformers' package is required for "
                    "embeddings. Install with: pip install sentence-transformers"
                ) from exc
            self._embedding_model = SentenceTransformer(self.embedding_model_name)
        return self._embedding_model

    async def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        system: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        if self._closed:
            raise AnalysisError("LocalModelBackend has been closed.")

        import torch

        messages: list[dict[str, str]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        input_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(input_text, return_tensors="pt").to(
            self.model.device
        )

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature

        def _generate() -> Any:
            with torch.no_grad():
                return self.model.generate(**inputs, **gen_kwargs)

        output_ids = await asyncio.to_thread(_generate)

        # Decode only the new tokens (strip the input)
        new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return response.strip()

    async def embed(self, text: str) -> list[float]:
        if self._closed:
            raise AnalysisError("LocalModelBackend has been closed.")
        model = self._get_embedding_model()
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._closed:
            raise AnalysisError("LocalModelBackend has been closed.")
        if not texts:
            return []
        model = self._get_embedding_model()
        embeddings = model.encode(texts, convert_to_numpy=True)
        return [emb.tolist() for emb in embeddings]

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                import torch

                del self.model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                logger.debug("Error during cleanup", exc_info=True)
            self._embedding_model = None
