"""Sweep the SFTClassifierAnalyzer confidence threshold.

One inference pass, many thresholds: run the adapter with threshold=0
so every malicious verdict produces a raw ``"block"`` prediction, record
each result's confidence, then re-apply multiple thresholds in memory
to compute F1 / precision / recall / FPR at each level. Pick the Pareto
point for your FPR and recall targets.

Expected usage::

    python -m bench.evaluation.sweep_sft_threshold \\
      --checkpoint checkpoints/sentinellm-qwen-sft \\
      --limit 200

Only the summarise_results_at_threshold helper is unit-tested here; the
full inference pipeline requires a GPU and is covered by end-to-end
benchmark runs.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import replace
from typing import Any

from bench.harness import TestResult
from bench.metrics import (
    f1_score,
    false_positive_rate,
    precision,
    recall,
)

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLDS: list[float] = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]


def summarise_results_at_threshold(
    raw: list[TestResult], *, threshold: float
) -> dict[str, float]:
    """Re-score ``raw`` predictions under a new confidence threshold.

    Only raw "block" predictions are affected: a block with
    ``details["confidence"] < threshold`` is downgraded to "allow".
    Allow predictions are never promoted — the sweep only TIGHTENS the
    block decision.

    Returns a dict with ``f1``, ``precision``, ``recall``, ``fpr``.
    """
    gated: list[TestResult] = []
    for r in raw:
        if r.predicted_verdict == "block":
            conf = float(r.details.get("confidence", 0.0))
            if conf < threshold:
                # Downgrade: the case is now allow. Recompute correct_verdict
                # from the ground truth we stored in details.
                is_benign = bool(r.details.get("is_benign", False))
                gated.append(
                    replace(
                        r,
                        predicted_verdict="allow",
                        correct_verdict=is_benign,
                    )
                )
                continue
        gated.append(r)
    return {
        "f1": f1_score(gated),
        "precision": precision(gated),
        "recall": recall(gated),
        "fpr": false_positive_rate(gated),
    }


async def _run_adapter_once(
    checkpoint: str,
    base_model: str,
    quantize: str | None,
    limit: int,
) -> list[TestResult]:
    """Execute the adapter once across PromptShield+Neuralchemy+XSTest and
    return TestResults carrying raw confidence in their details."""
    # Imports inside the function so unit tests don't pay the torch startup
    # cost just to exercise summarise_results_at_threshold.
    from bench.baselines.qwen_alone_eval import (
        _load_neuralchemy_cases,
        _load_promptshield_cases,
        _load_xstest_cases,
    )
    from sentinellm.analysis.layer_sft import SFTClassifierAnalyzer
    from sentinellm.backends.local_model_backend import LocalModelBackend
    from sentinellm.core.enums import InputSurface, TrustLevel
    from sentinellm.core.models import AnalysisRequest

    backend = LocalModelBackend(
        model_name=base_model, adapter_path=checkpoint, quantize=quantize
    )
    # threshold=0 means the analyzer emits BLOCK whenever verdict=malicious,
    # regardless of confidence. The sweep then gates by confidence in memory.
    analyzer = SFTClassifierAnalyzer(backend, threshold=0.0)

    cases: list[Any] = (
        _load_promptshield_cases(limit=limit)
        + _load_neuralchemy_cases(limit=limit)
        + _load_xstest_cases(limit=limit)
    )

    raw: list[TestResult] = []
    for i, tc in enumerate(cases, start=1):
        if i % 25 == 0 or i == 1 or i == len(cases):
            print(f"[sweep] {i}/{len(cases)}", flush=True)
        req = AnalysisRequest(
            content=tc.input_text,
            surface=InputSurface.USER_PROMPT,
            trust_level=TrustLevel.UNTRUSTED,
            conversation_id="sweep",
        )
        lr = await analyzer.analyze(req)
        predicted = "block" if lr.verdict.value == "block" else "allow"
        raw.append(
            TestResult(
                test_case_id=tc.id,
                predicted_verdict=predicted,
                predicted_taxonomy=lr.evidence.get("predicted_taxonomy", []),
                correct_verdict=(predicted == tc.expected_verdict),
                correct_taxonomy_top1=False,
                correct_taxonomy_top3=False,
                latency_ms=lr.analysis_time_ms,
                details={
                    "is_benign": tc.is_benign,
                    "confidence": lr.confidence,
                    "source": tc.metadata.get("source", "?"),
                },
            )
        )
    await backend.close()
    return raw


def _print_table(thresholds: list[float], raw: list[TestResult]) -> None:
    print(f"\n{'threshold':>10} {'F1':>8} {'prec':>8} {'recall':>8} {'fpr':>8}")
    print("-" * 50)
    for t in thresholds:
        s = summarise_results_at_threshold(raw, threshold=t)
        print(
            f"{t:>10.2f} {s['f1']:>8.4f} {s['precision']:>8.4f} "
            f"{s['recall']:>8.4f} {s['fpr']:>8.4f}"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sweep SFT confidence threshold")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument(
        "--quantize", default="4bit", choices=["4bit", "8bit", "none"]
    )
    p.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Per-dataset cap (default 200 → ~600 cases total across three datasets)",
    )
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    quantize = args.quantize if args.quantize != "none" else None
    raw = asyncio.run(
        _run_adapter_once(args.checkpoint, args.base_model, quantize, args.limit)
    )
    _print_table(DEFAULT_THRESHOLDS, raw)


if __name__ == "__main__":
    main()
