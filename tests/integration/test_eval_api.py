"""Integration tests for the /eval API routes.

Uses FastAPI TestClient with a mocked AnalysisPipeline so no real model
weights are loaded. Both dataset loaders (load_promptshield /
load_neuralchemy) are patched to return small in-memory datasets.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI
from starlette.testclient import TestClient

from GUI_backend.eval_router import create_eval_router


# ---------------------------------------------------------------------------
# Fake dataset helper
# ---------------------------------------------------------------------------


class _FakeDataset:
    """Minimal object that satisfies len() and __getitem__ like a HF Dataset."""

    def __init__(self, rows: list[dict]):
        self._rows = rows

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict:
        return self._rows[idx]


def _fake_ds(n: int = 3) -> _FakeDataset:
    rows = [
        {
            "content": f"sample prompt {i}",
            "label": i % 2,  # alternates benign / malicious
            "category": "T1" if i % 2 else "benign_general",
            "source_dataset": "test",
        }
        for i in range(n)
    ]
    return _FakeDataset(rows)


# ---------------------------------------------------------------------------
# SSE parse helper
# ---------------------------------------------------------------------------


def _parse_sse(text: str) -> list[dict]:
    """Extract JSON payloads from an SSE response body."""
    return [
        json.loads(line[6:])
        for line in text.splitlines()
        if line.startswith("data: ")
    ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_pipeline():
    """Pipeline that always returns a deterministic 'block' verdict."""
    fake_result = MagicMock()
    fake_result.final_verdict.value = "block"
    fake_result.taxonomy_matches = ["T1"]

    pipeline = MagicMock()
    pipeline.analyze = AsyncMock(return_value=fake_result)
    return pipeline


@pytest.fixture()
def client(mock_pipeline):
    """TestClient wired to a fresh FastAPI app with the eval router."""
    app = FastAPI()
    app.include_router(create_eval_router(mock_pipeline), prefix="/eval")
    return TestClient(app)


@pytest.fixture()
def patched_loaders():
    """Context manager fixture: patches both HF loaders to small fake datasets."""
    with (
        patch(
            "GUI_backend.eval_router._load_dataset_cases",
            side_effect=_fake_load_dataset_cases,
        ),
    ):
        yield


def _fake_load_dataset_cases(dataset_name: str, sample_size: int, seed: int):
    """Replacement for _load_dataset_cases that uses in-memory fake data."""
    from GUI_backend.eval_router import _dataset_row_to_testcase

    ds = _fake_ds(sample_size if sample_size > 0 else 0)
    return [_dataset_row_to_testcase(ds[i], i, dataset_name) for i in range(len(ds))]


# ---------------------------------------------------------------------------
# GET /eval/suites
# ---------------------------------------------------------------------------


class TestListSuites:
    def test_returns_suites_key(self, client):
        resp = client.get("/eval/suites")
        assert resp.status_code == 200
        assert "suites" in resp.json()

    def test_known_suites_present(self, client):
        names = client.get("/eval/suites").json()["suites"]
        assert "jailbreak" in names
        assert "prompt_injection" in names

    def test_init_not_present(self, client):
        names = client.get("/eval/suites").json()["suites"]
        assert "__init__" not in names


# ---------------------------------------------------------------------------
# POST /eval/start — error cases
# ---------------------------------------------------------------------------


class TestStartEvalErrors:
    def test_unknown_suite_returns_400(self, client, patched_loaders):
        resp = client.post(
            "/eval/start",
            json={"suites": ["bad_suite_xyz"], "sample_size": 0},
        )
        assert resp.status_code == 400
        assert "bad_suite_xyz" in resp.json()["detail"]

    def test_no_cases_returns_400(self, client):
        """sample_size=0 + no suites → both datasets empty → 400."""
        with patch(
            "GUI_backend.eval_router._load_both_dataset_cases",
            return_value=[],
        ):
            resp = client.post(
                "/eval/start",
                json={"suites": [], "sample_size": 0},
            )
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# POST /eval/start — streaming
# ---------------------------------------------------------------------------


class TestStartEvalStreaming:
    """Run a small eval (jailbreak suite, no dataset samples) with mocked loaders."""

    @pytest.fixture()
    def sse_response(self, client):
        """Run jailbreak suite (20 cases) with sample_size=0 (no dataset rows)."""
        with patch(
            "GUI_backend.eval_router._load_both_dataset_cases",
            return_value=[],
        ):
            resp = client.post(
                "/eval/start",
                json={"suites": ["jailbreak"], "sample_size": 0},
            )
        return resp

    @pytest.fixture()
    def sse_events(self, sse_response):
        return _parse_sse(sse_response.text)

    def test_response_is_200(self, sse_response):
        assert sse_response.status_code == 200

    def test_content_type_is_sse(self, sse_response):
        assert "text/event-stream" in sse_response.headers["content-type"]

    def test_progress_events_emitted(self, sse_events):
        progress = [e for e in sse_events if e.get("type") == "progress"]
        # jailbreak suite has 20 cases
        assert len(progress) == 20

    def test_progress_event_schema(self, sse_events):
        for ev in sse_events:
            if ev.get("type") == "progress":
                assert "done" in ev
                assert "total" in ev
                assert "percent" in ev

    def test_done_increments_by_one(self, sse_events):
        progress = [e for e in sse_events if e["type"] == "progress"]
        dones = [e["done"] for e in progress]
        assert dones == list(range(1, len(dones) + 1))

    def test_percent_reaches_100(self, sse_events):
        progress = [e for e in sse_events if e["type"] == "progress"]
        assert progress[-1]["percent"] == 100.0

    def test_complete_event_present(self, sse_events):
        complete = [e for e in sse_events if e.get("type") == "complete"]
        assert len(complete) == 1

    def test_complete_event_has_all_metrics(self, sse_events):
        complete = next(e for e in sse_events if e["type"] == "complete")
        for key in ("f1", "precision", "recall", "detection_rate", "false_positive_rate", "total_cases"):
            assert key in complete["metrics"], f"missing metric: {key}"

    def test_complete_event_total_cases_matches(self, sse_events):
        complete = next(e for e in sse_events if e["type"] == "complete")
        progress = [e for e in sse_events if e["type"] == "progress"]
        assert complete["metrics"]["total_cases"] == len(progress)

    def test_complete_event_has_run_id(self, sse_events):
        complete = next(e for e in sse_events if e["type"] == "complete")
        assert "run_id" in complete
        assert len(complete["run_id"]) > 0


# ---------------------------------------------------------------------------
# GET /eval/download/{run_id}
# ---------------------------------------------------------------------------


class TestDownloadCsv:
    """Run a tiny eval (2 suite cases), then download the CSV."""

    @pytest.fixture()
    def run_id_and_client(self, client):
        """Run benign_but_scary suite (20 cases) with no dataset samples."""
        with patch(
            "GUI_backend.eval_router._load_both_dataset_cases",
            return_value=[],
        ):
            resp = client.post(
                "/eval/start",
                json={"suites": ["benign_but_scary"], "sample_size": 0},
            )
        events = _parse_sse(resp.text)
        complete = next(e for e in events if e["type"] == "complete")
        return complete["run_id"], client

    def test_download_returns_200(self, run_id_and_client):
        run_id, c = run_id_and_client
        resp = c.get(f"/eval/download/{run_id}")
        assert resp.status_code == 200

    def test_content_type_csv(self, run_id_and_client):
        run_id, c = run_id_and_client
        resp = c.get(f"/eval/download/{run_id}")
        assert "text/csv" in resp.headers["content-type"]

    def test_csv_has_correct_headers(self, run_id_and_client):
        run_id, c = run_id_and_client
        text = c.get(f"/eval/download/{run_id}").text
        reader = csv.DictReader(io.StringIO(text))
        assert reader.fieldnames == ["prompt", "label", "action"]

    def test_csv_row_count_matches_total_cases(self, run_id_and_client):
        run_id, c = run_id_and_client
        # benign_but_scary has 20 cases
        text = c.get(f"/eval/download/{run_id}").text
        rows = list(csv.DictReader(io.StringIO(text)))
        assert len(rows) == 20

    def test_unknown_run_id_returns_404(self, client):
        resp = client.get("/eval/download/00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 404
