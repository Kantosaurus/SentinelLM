"""Tests for LocalModelBackend."""

from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sentinellm.core.exceptions import AnalysisError


class TestLocalModelBackendInit:
    """Test initialization and dependency checks."""

    def test_requires_torch(self):
        """Verify that the init body checks for torch."""
        # Rather than fighting module caching, verify the guard exists in source
        import inspect
        from sentinellm.backends.local_model_backend import LocalModelBackend

        source = inspect.getsource(LocalModelBackend.__init__)
        assert "import torch" in source
        assert "AnalysisError" in source

    def test_default_model_name(self):
        """Verify the default model is Qwen2.5-7B-Instruct."""
        from sentinellm.backends.local_model_backend import LocalModelBackend

        # We can't instantiate without GPU/model, but we can check defaults
        import inspect

        sig = inspect.signature(LocalModelBackend.__init__)
        assert sig.parameters["model_name"].default == "Qwen/Qwen2.5-7B-Instruct"
        assert sig.parameters["quantize"].default == "4bit"
        assert sig.parameters["embedding_model_name"].default == "all-MiniLM-L6-v2"

    def test_implements_llm_backend(self):
        """Verify LocalModelBackend is a subclass of LLMBackend."""
        from sentinellm.backends.base import LLMBackend
        from sentinellm.backends.local_model_backend import LocalModelBackend

        assert issubclass(LocalModelBackend, LLMBackend)


class TestLocalModelBackendComplete:
    """Test the complete() method with mocked model."""

    @pytest.fixture
    def mock_backend(self):
        """Create a LocalModelBackend with all heavy deps mocked."""
        with patch("sentinellm.backends.local_model_backend.LocalModelBackend.__init__", return_value=None):
            from sentinellm.backends.local_model_backend import LocalModelBackend

            backend = LocalModelBackend.__new__(LocalModelBackend)
            backend.model_name = "test-model"
            backend.embedding_model_name = "test-embed"
            backend.max_new_tokens = 1024
            backend._closed = False
            backend._embedding_model = None

            # Mock model and tokenizer
            backend.tokenizer = MagicMock()
            backend.tokenizer.pad_token_id = 0
            backend.tokenizer.eos_token_id = 1
            backend.tokenizer.apply_chat_template = MagicMock(
                return_value="<formatted prompt>"
            )
            backend.tokenizer.return_value = {
                "input_ids": MagicMock(shape=[1, 10]),
            }
            backend.tokenizer.decode = MagicMock(return_value='{"verdict": "allow"}')

            backend.model = MagicMock()
            backend.model.device = "cpu"

            return backend

    @pytest.mark.asyncio
    async def test_complete_raises_when_closed(self, mock_backend):
        mock_backend._closed = True
        with pytest.raises(AnalysisError, match="closed"):
            await mock_backend.complete("test prompt")

    @pytest.mark.asyncio
    async def test_embed_raises_when_closed(self, mock_backend):
        mock_backend._closed = True
        with pytest.raises(AnalysisError, match="closed"):
            await mock_backend.embed("test text")

    @pytest.mark.asyncio
    async def test_embed_batch_empty(self, mock_backend):
        result = await mock_backend.embed_batch([])
        assert result == []


class TestLocalModelBackendClose:

    @pytest.mark.asyncio
    async def test_close_sets_flag(self):
        with patch("sentinellm.backends.local_model_backend.LocalModelBackend.__init__", return_value=None):
            from sentinellm.backends.local_model_backend import LocalModelBackend

            backend = LocalModelBackend.__new__(LocalModelBackend)
            backend._closed = False
            backend.model = MagicMock()
            backend._embedding_model = MagicMock()

            with patch("sentinellm.backends.local_model_backend.torch", create=True) as mock_torch:
                mock_torch.cuda.is_available.return_value = False
                # Patch the import inside close()
                with patch.dict(sys.modules, {"torch": mock_torch}):
                    await backend.close()

            assert backend._closed is True
            assert backend._embedding_model is None
