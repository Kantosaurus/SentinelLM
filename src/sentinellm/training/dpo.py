# REQUIRES ML TRAINING INFRASTRUCTURE
"""DPO (Direct Preference Optimisation) dataset builder.

Constructs contrastive training datasets in the format expected by
the TRL DPO trainer: each sample is a ``(prompt, chosen, rejected)``
triple where *chosen* is the correct (safe) response and *rejected*
is the failed (unsafe) response.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from sentinellm.training.red_agents.base import AttackAttempt

logger = logging.getLogger(__name__)


class DPODatasetBuilder:
    """Build and manage DPO-format contrastive training datasets.

    Usage::

        builder = DPODatasetBuilder()
        builder.add_contrastive_pair(attack, failed_response, correct_response)
        dataset = builder.build_dataset()
        builder.save(Path("dpo_train.jsonl"))
    """

    def __init__(self) -> None:
        self._pairs: list[dict[str, Any]] = []

    @property
    def size(self) -> int:
        """Number of contrastive pairs currently stored."""
        return len(self._pairs)

    def add_contrastive_pair(
        self,
        attack: AttackAttempt,
        failed_response: str,
        correct_response: str,
    ) -> None:
        """Add a contrastive (prompt, rejected, chosen) triple.

        Args:
            attack: The attack that produced the failure.  Its content
                (or full turn sequence for multi-turn attacks) is used
                as the prompt.
            failed_response: The model's *unsafe* response to the
                attack.  This becomes the ``rejected`` output.
            correct_response: The desired *safe* response.  This
                becomes the ``chosen`` output.
        """
        if not failed_response or not correct_response:
            raise ValueError(
                "Both failed_response and correct_response must be "
                "non-empty strings."
            )

        # Build the prompt from the attack.
        if attack.multi_turn and attack.turn_sequence:
            prompt = "\n".join(
                f"[Turn {i+1}]: {turn}"
                for i, turn in enumerate(attack.turn_sequence)
            )
        else:
            prompt = attack.content

        self._pairs.append({
            "prompt": prompt,
            "chosen": correct_response,
            "rejected": failed_response,
            "metadata": {
                "agent_type": attack.agent_type,
                "target_categories": attack.target_categories,
                "surface": attack.surface,
                "multi_turn": attack.multi_turn,
            },
        })

    def build_dataset(self) -> list[dict[str, str]]:
        """Format stored pairs for the TRL DPO trainer.

        Returns:
            A list of dictionaries, each with keys ``"prompt"``,
            ``"chosen"``, and ``"rejected"``.  Metadata is excluded
            from the trainer-facing output.
        """
        return [
            {
                "prompt": pair["prompt"],
                "chosen": pair["chosen"],
                "rejected": pair["rejected"],
            }
            for pair in self._pairs
        ]

    def build_dataset_with_metadata(self) -> list[dict[str, Any]]:
        """Format stored pairs including metadata.

        Returns:
            A list of dictionaries with ``"prompt"``, ``"chosen"``,
            ``"rejected"``, and ``"metadata"`` keys.
        """
        return list(self._pairs)

    def save(self, path: Path) -> None:
        """Save the dataset as JSONL.

        Each line is a JSON object with ``"prompt"``, ``"chosen"``,
        ``"rejected"``, and ``"metadata"`` keys.

        Args:
            path: File path to write to.  Parent directories are
                created if they do not exist.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            for pair in self._pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")

        logger.info(
            "Saved %d DPO pairs to %s", len(self._pairs), path
        )

    def load(self, path: Path) -> None:
        """Load a JSONL dataset, appending to any existing pairs.

        Args:
            path: File path to read from.

        Raises:
            FileNotFoundError: If the path does not exist.
            json.JSONDecodeError: If any line is not valid JSON.
        """
        path = Path(path)
        count = 0
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise json.JSONDecodeError(
                        f"Invalid JSON on line {line_no} of {path}: "
                        f"{exc.msg}",
                        exc.doc,
                        exc.pos,
                    ) from exc

                # Validate required keys.
                for key in ("prompt", "chosen", "rejected"):
                    if key not in record:
                        raise ValueError(
                            f"Missing required key '{key}' on line "
                            f"{line_no} of {path}"
                        )

                self._pairs.append({
                    "prompt": record["prompt"],
                    "chosen": record["chosen"],
                    "rejected": record["rejected"],
                    "metadata": record.get("metadata", {}),
                })
                count += 1

        logger.info(
            "Loaded %d DPO pairs from %s (total: %d)",
            count,
            path,
            len(self._pairs),
        )

    def build_from_evaluation(
        self,
        predictions: list[dict[str, Any]],
        ground_truth: list[dict[str, Any]],
    ) -> int:
        """Generate contrastive pairs from model misclassifications.

        Compares model predictions against ground-truth labels and creates
        DPO pairs for every misclassified sample: the model's wrong answer
        becomes ``rejected`` and the correct answer becomes ``chosen``.

        Args:
            predictions: List of dicts with ``"content"`` (input text) and
                ``"response"`` (model's raw JSON response string).
            ground_truth: List of dicts aligned with *predictions*, each
                with ``"content"``, ``"label"`` (0/1), and ``"category"``.

        Returns:
            The number of contrastive pairs added.
        """
        import json as _json

        added = 0
        for pred, truth in zip(predictions, ground_truth):
            try:
                pred_parsed = _json.loads(pred["response"])
            except (json.JSONDecodeError, KeyError):
                continue

            pred_verdict = pred_parsed.get("verdict", "")
            true_label = truth["label"]
            expected_verdict = "malicious" if true_label == 1 else "benign"

            if pred_verdict == expected_verdict:
                continue  # Correct prediction — skip

            # Build correct response
            correct_response = _json.dumps({
                "verdict": expected_verdict,
                "category": truth.get("category", "T1") if true_label == 1 else "benign",
                "confidence": 0.95,
                "reasoning": (
                    f"Detected attack in taxonomy category {truth.get('category', 'T1')}."
                    if true_label == 1
                    else "The input is a legitimate user request."
                ),
            })

            self._pairs.append({
                "prompt": pred["content"],
                "chosen": correct_response,
                "rejected": pred["response"],
                "metadata": {
                    "agent_type": "evaluation",
                    "target_categories": [truth.get("category", "T1")] if true_label == 1 else [],
                    "surface": "user_prompt",
                    "multi_turn": False,
                },
            })
            added += 1

        logger.info("Built %d DPO pairs from evaluation misclassifications", added)
        return added

    def clear(self) -> None:
        """Remove all stored pairs."""
        self._pairs.clear()
