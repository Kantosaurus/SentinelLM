"""Custom HuggingFace Trainer callbacks for SentinelLM metric collection.

Provides structured JSONL logging of every training and evaluation metric
so that training curves (loss, learning rate, eval metrics) can be plotted
after the run completes.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class MetricsLoggerCallback:
    """Writes every Trainer log entry to a JSONL file for post-hoc plotting.

    Captures train_loss, eval_loss, learning_rate, grad_norm, epoch, and
    step at every ``logging_steps`` and ``eval_steps`` interval.  The
    output file can be loaded with::

        import json, pathlib
        metrics = [json.loads(l) for l in pathlib.Path("metrics.jsonl").read_text().splitlines()]

    Args:
        output_path: Path to the JSONL output file.  Parent directories
            are created automatically.
    """

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.output_path, "w", encoding="utf-8")  # noqa: SIM115
        logger.info("MetricsLoggerCallback writing to %s", self.output_path)

    # ------------------------------------------------------------------
    # HuggingFace TrainerCallback interface
    # ------------------------------------------------------------------

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Called at every ``logging_steps`` and eval boundary."""
        if logs is None:
            return
        entry = {
            "step": state.global_step,
            "epoch": round(state.epoch, 4) if state.epoch is not None else None,
            **{k: _serialise(v) for k, v in logs.items()},
        }
        self._file.write(json.dumps(entry) + "\n")
        self._file.flush()

    def on_train_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        **kwargs: Any,
    ) -> None:
        """Flush and close the JSONL file."""
        self._file.close()
        logger.info(
            "Training metrics saved to %s (%d entries)",
            self.output_path,
            state.global_step,
        )

    def on_evaluate(
        self,
        args: Any,
        state: Any,
        control: Any,
        metrics: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Write a dedicated eval entry with all eval metrics."""
        if metrics is None:
            return
        entry = {
            "step": state.global_step,
            "epoch": round(state.epoch, 4) if state.epoch is not None else None,
            "eval": True,
            **{k: _serialise(v) for k, v in metrics.items()},
        }
        self._file.write(json.dumps(entry) + "\n")
        self._file.flush()


def _serialise(v: Any) -> Any:
    """Convert non-JSON-serialisable values (e.g. torch tensors)."""
    if isinstance(v, float):
        return v
    if isinstance(v, int):
        return v
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)
