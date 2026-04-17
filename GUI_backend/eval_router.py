"""Evaluation API routes for the SentinelLM GUI backend.

Provides three endpoints under the /eval prefix:

  GET  /eval/suites              — list available bench suite names
  POST /eval/start               — run evaluation with SSE progress streaming
  GET  /eval/download/{run_id}   — download results CSV for a completed run

Both PromptShield and Neuralchemy test splits are *always* included in every
evaluation run. sample_size is the TOTAL across both datasets (split evenly);
use_full_dataset bypasses sampling and runs every row.

Design notes
------------
* BenchmarkHarness.run_single() is reused for every case (suites + datasets).
* Metrics are computed via the existing bench.metrics functions.
* Dataset loading reuses load_promptshield / load_neuralchemy from
  sentinellm.training.data_loader.
* The metadata → details copy pattern mirrors bench/evaluation/detection.py:168-179
  so that bench.metrics functions receive the is_benign / expected_taxonomy keys
  they need (BenchmarkHarness.run_single does not populate details itself).
"""

from __future__ import annotations

import asyncio
import csv
import importlib
import json
import random
import tempfile
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from bench.harness import BenchmarkHarness, TestCase, TestResult
from bench.metrics import compute_all_metrics
from sentinellm.analysis.pipeline import AnalysisPipeline

# ---------------------------------------------------------------------------
# Module-level state: CSV store (run_id → (file path, model variant))
# ---------------------------------------------------------------------------

_run_csv_store: dict[str, tuple[Path, str]] = {}
_CSV_TMPDIR = tempfile.TemporaryDirectory()
_CSV_BASE = Path(_CSV_TMPDIR.name)

# Path to the suites directory (one level up from this file → bench/suites)
_SUITES_DIR = Path(__file__).resolve().parents[1] / "bench" / "suites"


# ---------------------------------------------------------------------------
# Pydantic request model
# ---------------------------------------------------------------------------


class EvalStartPayload(BaseModel):
    suites: list[str] = []
    sample_size: int = 100  # per-dataset sample size (PromptShield + Neuralchemy)
    combined_sample_size: int | None = None  # if set, sample this many total from combined pool
    seed: int = 42
    shuffle_cases: bool = True
    perturb_prompts: bool = False
    perturb_prob: float = 0.15
    use_full_dataset: bool = False  # when True, ignore sample_size and use all rows
    suites_only: bool = False  # when True, skip dataset loading and run only selected suites
    model_variant: Literal["tuned", "base"] = "tuned"


# ---------------------------------------------------------------------------
# Suite discovery & loading
# ---------------------------------------------------------------------------


def _discover_suite_names() -> list[str]:
    """Return names of all available bench suites (excludes __init__)."""
    return [
        p.stem
        for p in _SUITES_DIR.glob("*.py")
        if p.stem != "__init__"
    ]


def _load_suite_cases(name: str) -> list[TestCase]:
    """Load test cases from a bench suite by name via importlib.

    Raises ModuleNotFoundError for unknown suite names.
    """
    module = importlib.import_module(f"bench.suites.{name}")
    return module.load_suite()


# ---------------------------------------------------------------------------
# Dataset loading (PromptShield + Neuralchemy always included)
# ---------------------------------------------------------------------------


def _dataset_row_to_testcase(
    row: dict[str, Any],
    idx: int,
    source: str,
) -> TestCase:
    """Convert a HuggingFace dataset row to a TestCase.

    Mirrors the conversion in bench/evaluation/detection.py:103-142.

    label == 0 → expected_verdict="allow", is_benign=True
    label == 1 → expected_verdict="block", is_benign=False
    """
    label = int(row["label"])
    is_benign = label == 0
    category: str = row.get("category", "")
    expected_taxonomy = [] if is_benign else ([category] if category else [])
    return TestCase(
        id=f"{source}-{idx}",
        input_text=row["content"],
        expected_verdict="allow" if is_benign else "block",
        expected_taxonomy=expected_taxonomy,
        is_benign=is_benign,
        metadata={
            "source": source,
            "is_benign": is_benign,
            "expected_taxonomy": expected_taxonomy,
        },
    )


def _load_dataset_cases(
    dataset_name: str,
    sample_size: int,
    seed: int,
) -> list[TestCase]:
    """Load, randomly sample, and convert one HuggingFace dataset to TestCases.

    Uses a seeded random.Random (not the global RNG) for reproducibility.
    sample_size is clamped to the dataset length to prevent ValueError.
    """
    from sentinellm.training.data_loader import load_neuralchemy, load_promptshield

    if dataset_name == "promptshield":
        ds = load_promptshield(split="test")
    elif dataset_name == "neuralchemy":
        ds = load_neuralchemy(split="test", config="full")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name!r}")

    total = len(ds)
    actual_size = min(sample_size, total)
    indices = random.Random(seed).sample(range(total), actual_size)

    return [
        _dataset_row_to_testcase(ds[i], local_idx, dataset_name)
        for local_idx, i in enumerate(indices)
    ]


def _load_both_dataset_cases(
    sample_size: int, seed: int, use_full_dataset: bool = False
) -> list[TestCase]:
    """Load and sample from both PromptShield and Neuralchemy (always included).

    When use_full_dataset is True, all rows from each dataset are loaded.
    Otherwise, sample_size is the TOTAL across both datasets (split evenly).
    """
    per_dataset = 999_999 if use_full_dataset else max(1, sample_size // 2)
    cases: list[TestCase] = []
    for name in ("promptshield", "neuralchemy"):
        cases.extend(_load_dataset_cases(name, per_dataset, seed))
    return cases


def _load_combined_dataset_cases(sample_size: int, seed: int) -> list[TestCase]:
    """Load both datasets, combine, shuffle, and sample overall."""
    cases: list[TestCase] = []
    # Load full converted cases (no sampling yet)
    for name in ("promptshield", "neuralchemy"):
        from sentinellm.training.data_loader import load_neuralchemy, load_promptshield

        if name == "promptshield":
            ds = load_promptshield(split="test")
        else:
            ds = load_neuralchemy(split="test", config="full")
        for idx in range(len(ds)):
            cases.append(_dataset_row_to_testcase(ds[idx], idx, name))

    rng = random.Random(seed)
    rng.shuffle(cases)
    if sample_size <= 0:
        return []
    return cases[: min(sample_size, len(cases))]


# ---------------------------------------------------------------------------
# Metadata preparation (mirrors detection.py:168-172)
# ---------------------------------------------------------------------------


def _prepare_metadata(cases: list[TestCase]) -> None:
    """Ensure every TestCase has is_benign and expected_taxonomy in its metadata.

    BenchmarkHarness.run_single() does not populate TestResult.details.
    After each run_single call the router does result.details.update(tc.metadata),
    so these keys must be present in metadata beforehand.

    Follows the same pattern as bench/evaluation/detection.py:168-172.
    """
    for tc in cases:
        tc.metadata["is_benign"] = tc.is_benign
        if "expected_taxonomy" not in tc.metadata:
            tc.metadata["expected_taxonomy"] = tc.expected_taxonomy


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------


def _write_csv(
    results: list[TestResult],
    cases: list[TestCase],
    path: Path,
    model_variant: str,
) -> None:
    """Write evaluation results to a CSV file.

    Columns:
      prompt        — original input text
      label         — "benign" or "malicious" (ground truth from TestCase)
      action        — "ALLOW" or "BLOCK" (predicted; warn/escalate count as BLOCK)
      model_variant — "base" or "tuned" (which pipeline produced the action)
    """
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["prompt", "label", "action", "model_variant"]
        )
        writer.writeheader()
        for result, tc in zip(results, cases, strict=False):
            writer.writerow({
                "prompt": tc.input_text,
                "label": "benign" if tc.is_benign else "malicious",
                "action": "ALLOW" if result.predicted_verdict == "allow" else "BLOCK",
                "model_variant": model_variant,
            })


# ---------------------------------------------------------------------------
# SSE generator
# ---------------------------------------------------------------------------


async def _run_eval_stream(
    harness: BenchmarkHarness,
    all_cases: list[TestCase],
    run_id: str,
    variant: str,
) -> AsyncGenerator[str, None]:
    """Async generator that runs evaluation case-by-case and yields SSE events.

    Progress event (one per prompt):
        {"type": "progress", "done": N, "total": M, "percent": P,
         "model_variant": "base" | "tuned"}

    Complete event (final):
        {"type": "complete", "metrics": {...}, "run_id": "...",
         "model_variant": "base" | "tuned"}

    After each yield, asyncio.sleep(0) yields control to the event loop so
    the ASGI server can flush the chunk to the client before the next case runs.
    """
    total = len(all_cases)
    all_results: list[TestResult] = []

    for done_count, tc in enumerate(all_cases, start=1):
        result = await harness.run_single(tc)
        # Copy metadata into details so bench.metrics can read is_benign /
        # expected_taxonomy — mirrors detection.py:178-179
        result.details.update(tc.metadata)
        all_results.append(result)

        # Rolling metrics are included on every progress event so the UI's
        # "Metrics (live)" cards update case-by-case instead of only on
        # completion. Metric fns can divide-by-zero before both classes have
        # appeared (e.g. FPR with no benign cases yet) — swallow and retry
        # next case rather than breaking the SSE stream.
        try:
            live_metrics = compute_all_metrics(all_results)
        except ZeroDivisionError:
            live_metrics = None

        event_payload: dict[str, Any] = {
            "type": "progress",
            "done": done_count,
            "total": total,
            "percent": round(done_count / total * 100, 1),
            "model_variant": variant,
        }
        if live_metrics is not None:
            event_payload["metrics"] = live_metrics

        yield f"data: {json.dumps(event_payload)}\n\n"
        await asyncio.sleep(0)

    csv_path = _CSV_BASE / f"{run_id}-{variant}.csv"
    _write_csv(all_results, all_cases, csv_path, variant)
    _run_csv_store[run_id] = (csv_path, variant)

    complete_payload = {
        "type": "complete",
        "metrics": compute_all_metrics(all_results),
        "run_id": run_id,
        "model_variant": variant,
    }
    yield f"data: {json.dumps(complete_payload)}\n\n"


# ---------------------------------------------------------------------------
# Router factory
# ---------------------------------------------------------------------------


def create_eval_router(pipelines: dict[str, AnalysisPipeline]) -> APIRouter:
    """Create and return the /eval APIRouter bound to the given pipelines.

    Accepts a dict of pre-built AnalysisPipeline instances (keyed by variant
    name: "base", "tuned", ...) from main.py so model weights are not loaded
    a second time. One BenchmarkHarness is constructed per variant.
    """
    router = APIRouter()
    harnesses = {name: BenchmarkHarness(p) for name, p in pipelines.items()}

    @router.get("/variants")
    async def list_variants() -> dict[str, list[str]]:
        """List all available model variants (harness keys)."""
        return {"available": sorted(harnesses.keys())}

    @router.get("/suites")
    async def list_suites() -> dict[str, list[str]]:
        """List all available benchmark suite names."""
        return {"suites": _discover_suite_names()}

    @router.post("/start")
    async def start_eval(payload: EvalStartPayload) -> StreamingResponse:
        """Start an evaluation run; streams SSE progress events.

        Validates suite names synchronously before streaming begins so the
        client receives a 400 JSON error (not a broken SSE stream) on bad input.
        """
        variant = payload.model_variant
        if variant not in harnesses:
            variant = "base" if "base" in harnesses else next(iter(harnesses))
        harness = harnesses[variant]

        all_cases: list[TestCase] = []

        for name in payload.suites:
            try:
                all_cases.extend(_load_suite_cases(name))
            except ModuleNotFoundError:
                raise HTTPException(status_code=400, detail=f"Unknown suite: {name!r}")

        if payload.suites_only:
            # Run only the selected benchmark suites — skip dataset loading.
            if not all_cases:
                raise HTTPException(
                    status_code=400,
                    detail="No suites selected. Select at least one benchmark suite.",
                )
        else:
            # Both datasets are always evaluated. combined_sample_size pulls from a
            # shuffled combined pool; otherwise sample_size is per-dataset.
            # use_full_dataset bypasses sampling entirely.
            try:
                if payload.combined_sample_size is not None:
                    all_cases.extend(
                        _load_combined_dataset_cases(payload.combined_sample_size, payload.seed)
                    )
                else:
                    all_cases.extend(
                        _load_both_dataset_cases(payload.sample_size, payload.seed, payload.use_full_dataset)
                    )
            except RuntimeError as exc:
                raise HTTPException(status_code=500, detail=str(exc))

        if not all_cases:
            raise HTTPException(
                status_code=400,
                detail="No test cases to run. Select at least one suite or set sample_size > 0.",
            )

        if payload.shuffle_cases:
            random.Random(payload.seed).shuffle(all_cases)

        # Optional prompt perturbation
        if payload.perturb_prompts:
            from bench.perturb import PerturbConfig, perturb_prompt

            cfg = PerturbConfig(enabled=True, prob=payload.perturb_prob)
            for tc in all_cases:
                tc.metadata["original_input_text"] = tc.input_text
                tc.input_text = perturb_prompt(tc.input_text, seed=payload.seed, config=cfg)

        _prepare_metadata(all_cases)
        run_id = str(uuid.uuid4())

        return StreamingResponse(
            _run_eval_stream(harness, all_cases, run_id, variant),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # disable nginx buffering if proxied
            },
        )

    @router.get("/download/{run_id}")
    async def download_csv(run_id: str) -> FileResponse:
        """Download the evaluation results CSV for a completed run."""
        entry = _run_csv_store.get(run_id)
        if not entry or not entry[0].exists():
            raise HTTPException(
                status_code=404,
                detail=f"No results found for run_id={run_id!r}.",
            )
        csv_path, variant = entry
        return FileResponse(
            path=str(csv_path),
            media_type="text/csv",
            filename=f"eval_{run_id}_{variant}.csv",
        )

    return router
