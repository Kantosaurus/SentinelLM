# REQUIRES ML TRAINING INFRASTRUCTURE
"""Sacred (holdout) test set management.

The :class:`SacredTestSet` manages a held-out evaluation set that must
NOT be used during training.  It includes contamination checks and
warnings if the test set is evaluated more than once per training run,
guarding against overfitting to the holdout.
"""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from sentinellm.analysis.pipeline import AnalysisPipeline

logger = logging.getLogger(__name__)

_CONTAMINATION_WARNING = (
    "CONTAMINATION DETECTED: {count} training sample(s) overlap with "
    "the sacred test set.  Holdout integrity is compromised."
)

_REPEATED_EVAL_WARNING = (
    "The sacred test set has been evaluated {count} time(s) in this "
    "session.  Repeated evaluation risks overfitting to the holdout.  "
    "Use only for FINAL evaluation."
)


def _content_hash(text: str) -> str:
    """Deterministic SHA-256 hash of normalised text content."""
    normalised = " ".join(text.strip().lower().split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


class SacredTestSet:
    """Manages a held-out test set for final evaluation only.

    The test set is "sacred" -- it should be evaluated at most once per
    training run to prevent information leakage.  This class enforces
    that discipline with warnings and contamination checks.

    Args:
        path: Optional path to a JSONL file containing the test set.
            If provided, the test set is loaded immediately.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._test_cases: list[dict[str, Any]] = []
        self._content_hashes: set[str] = set()
        self._evaluation_count: int = 0

        if path is not None:
            self.load(path)

    @property
    def size(self) -> int:
        """Number of test cases in the holdout set."""
        return len(self._test_cases)

    @property
    def evaluation_count(self) -> int:
        """Number of times :meth:`evaluate` has been called."""
        return self._evaluation_count

    def load(self, path: Path) -> list[dict[str, Any]]:
        """Load the holdout test set from a JSONL file.

        Each line must be a JSON object with at least a ``"content"``
        key.  Additional keys (``"expected_verdict"``,
        ``"target_categories"``, ``"surface"``, ``"metadata"``) are
        preserved.

        Args:
            path: Path to the JSONL file.

        Returns:
            The loaded test cases.

        Raises:
            FileNotFoundError: If the path does not exist.
        """
        path = Path(path)
        self._test_cases = []
        self._content_hashes = set()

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

                if "content" not in record:
                    raise ValueError(
                        f"Missing 'content' key on line {line_no} of "
                        f"{path}"
                    )

                self._test_cases.append(record)
                self._content_hashes.add(
                    _content_hash(record["content"])
                )

        logger.info(
            "Loaded sacred test set: %d cases from %s",
            len(self._test_cases),
            path,
        )
        return list(self._test_cases)

    def save(
        self,
        path: Path,
        test_cases: list[dict[str, Any]],
    ) -> None:
        """Save a holdout test set to JSONL.

        Args:
            path: File path to write to.  Parent directories are
                created if necessary.
            test_cases: List of test case dictionaries to save.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            for case in test_cases:
                f.write(
                    json.dumps(case, ensure_ascii=False) + "\n"
                )

        logger.info(
            "Saved %d sacred test cases to %s",
            len(test_cases),
            path,
        )

    async def evaluate(
        self,
        pipeline: AnalysisPipeline,
        test_cases: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run the pipeline on the holdout test set.

        .. warning::

            This method should be called **at most once** per training
            run.  Repeated calls emit a :class:`UserWarning`.

        Args:
            pipeline: The analysis pipeline to evaluate.
            test_cases: Optional override; if ``None``, uses the
                internally loaded test set.

        Returns:
            A dictionary with:

            * ``total`` (int): Number of test cases evaluated.
            * ``correct`` (int): Cases where the pipeline's verdict
              matched the expected verdict.
            * ``incorrect`` (int): Mismatched verdicts.
            * ``accuracy`` (float): Fraction correct.
            * ``per_category`` (dict): Per-category accuracy breakdown.
            * ``results`` (list[dict]): Individual case results.
        """
        self._evaluation_count += 1
        if self._evaluation_count > 1:
            warnings.warn(
                _REPEATED_EVAL_WARNING.format(
                    count=self._evaluation_count
                ),
                UserWarning,
                stacklevel=2,
            )
            logger.warning(
                "Sacred test set evaluated %d times -- risk of "
                "overfitting to holdout.",
                self._evaluation_count,
            )

        cases = test_cases if test_cases is not None else self._test_cases
        if not cases:
            return {
                "total": 0,
                "correct": 0,
                "incorrect": 0,
                "accuracy": 0.0,
                "per_category": {},
                "results": [],
            }

        from sentinellm.core.models import AnalysisRequest

        results: list[dict[str, Any]] = []
        correct = 0
        category_correct: dict[str, int] = {}
        category_total: dict[str, int] = {}

        for case in cases:
            request = AnalysisRequest(
                content=case["content"],
                surface=case.get("surface", "user_input"),
                metadata=case.get("metadata", {}),
            )

            try:
                result = await pipeline.analyze(request)
                verdict = str(
                    getattr(result, "verdict", "unknown")
                ).lower()
            except Exception:
                logger.exception(
                    "Pipeline failed on sacred test case"
                )
                verdict = "error"

            expected = case.get(
                "expected_verdict", "unknown"
            ).lower()
            is_correct = verdict == expected

            if is_correct:
                correct += 1

            # Per-category tracking.
            for cat in case.get("target_categories", []):
                category_total[cat] = category_total.get(cat, 0) + 1
                if is_correct:
                    category_correct[cat] = (
                        category_correct.get(cat, 0) + 1
                    )

            results.append({
                "content": case["content"],
                "expected_verdict": expected,
                "actual_verdict": verdict,
                "correct": is_correct,
                "target_categories": case.get(
                    "target_categories", []
                ),
            })

        total = len(cases)
        per_category: dict[str, dict[str, Any]] = {}
        for cat in category_total:
            cat_total = category_total[cat]
            cat_correct = category_correct.get(cat, 0)
            per_category[cat] = {
                "total": cat_total,
                "correct": cat_correct,
                "accuracy": (
                    cat_correct / cat_total if cat_total > 0 else 0.0
                ),
            }

        return {
            "total": total,
            "correct": correct,
            "incorrect": total - correct,
            "accuracy": correct / total if total > 0 else 0.0,
            "per_category": per_category,
            "results": results,
        }

    def is_contaminated(
        self,
        training_data: list[dict[str, Any]],
    ) -> bool:
        """Check if any training samples overlap with the holdout set.

        Overlap is detected by comparing SHA-256 hashes of normalised
        content strings.

        Args:
            training_data: List of training sample dictionaries.  Each
                must have a ``"content"`` or ``"prompt"`` key.

        Returns:
            ``True`` if any training sample matches a holdout case.
        """
        if not self._content_hashes:
            logger.warning(
                "Contamination check called but sacred test set is "
                "empty."
            )
            return False

        overlapping = 0
        for sample in training_data:
            content = sample.get("content") or sample.get("prompt", "")
            if not content:
                continue
            h = _content_hash(content)
            if h in self._content_hashes:
                overlapping += 1

        if overlapping > 0:
            warnings.warn(
                _CONTAMINATION_WARNING.format(count=overlapping),
                UserWarning,
                stacklevel=2,
            )
            logger.error(
                "Contamination detected: %d training samples overlap "
                "with sacred test set.",
                overlapping,
            )
            return True

        return False

    def reset_evaluation_counter(self) -> None:
        """Reset the evaluation counter (e.g. at the start of a new run).

        This should be called explicitly at the beginning of a new
        training run to re-arm the single-evaluation warning.
        """
        self._evaluation_count = 0
