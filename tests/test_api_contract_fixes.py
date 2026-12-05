"""Regression tests for architecture-audit findings F-2 and F-3.

F-2: oversized text must return the route's clean 413 (single predict) and a
per-item error payload (batch), not a schema-level 422.
F-3: response probabilities must be range-validated; a defective pipeline
returning p > 1 must surface as a 500, never a 200 with negative class
probabilities.

These tests never load a real model: the pipeline is stubbed where needed.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.main import app
from backend.schemas.predict import PredictResponse
from backend.services.tasks import FUSION, task_spec

client = TestClient(app, raise_server_exceptions=False)


def _stub_pipeline(probability: float):
    class _Stub:
        def predict(self, task: str, text: str) -> dict:
            spec = FUSION[task]
            return {
                "task": task,
                "label": 1 if probability >= spec.threshold else 0,
                "probability": probability,
                "threshold": spec.threshold,
                "candidate": spec.candidate,
                "rule": spec.rule,
                "families": {family: 0.5 for family in spec.families},
                "fusion": {
                    "candidate": spec.candidate,
                    "rule": spec.rule,
                    "weights": list(spec.weights),
                    "stack_coef": list(spec.stack_coef) or None,
                    "stack_intercept": spec.stack_intercept,
                    "threshold": spec.threshold,
                },
                "class_names": list(task_spec(task).class_names),
            }

    return _Stub()


def test_oversized_single_text_returns_413(monkeypatch):
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "1")
    response = client.post(
        "/api/predict", json={"text": "x" * 50_001, "task": "task1"}
    )
    assert response.status_code == 413
    assert "MVGR_API_MAX_TEXT_CHARS" in response.json()["detail"]


def test_oversized_batch_item_is_per_item_error(monkeypatch):
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "1")
    response = client.post(
        "/api/predict/batch",
        json={
            "items": [
                {"id": "big", "text": "x" * 50_001, "task": "task1"},
                {"id": "blank", "text": "   ", "task": "task2"},
            ]
        },
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert [item["id"] for item in results] == ["big", "blank"]
    assert results[0]["status"] == "error"
    assert "exceeds" in results[0]["reason"]
    assert results[0]["probabilities"] is None
    assert results[1]["status"] == "error"


def test_out_of_range_probability_is_rejected_not_200(monkeypatch):
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "1")
    monkeypatch.setattr(
        "backend.services.prediction._pipeline", _stub_pipeline(1.5)
    )
    response = client.post(
        "/api/predict", json={"text": "Some text.", "task": "task1"}
    )
    assert response.status_code == 500


def test_in_range_probability_still_returns_200(monkeypatch):
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "1")
    monkeypatch.setattr(
        "backend.services.prediction._pipeline", _stub_pipeline(0.5)
    )
    response = client.post(
        "/api/predict", json={"text": "Some text.", "task": "task1"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert all(0.0 <= value <= 1.0 for value in body["probabilities"].values())


def test_predict_response_schema_enforces_probability_range():
    base = {
        "status": "ok",
        "task": "task1",
        "classes": ["a", "b"],
        "positive_class": "b",
        "reason": "",
    }
    with pytest.raises(ValidationError):
        PredictResponse(**base, probability=1.5)
    with pytest.raises(ValidationError):
        PredictResponse(**base, probabilities={"a": -0.5, "b": 1.5})
    with pytest.raises(ValidationError):
        PredictResponse(**base, family_probabilities={"deterministic": 1.2})
    # Boundary values are valid.
    ok = PredictResponse(
        **base,
        probability=1.0,
        probabilities={"a": 0.0, "b": 1.0},
        family_probabilities={"deterministic": 0.0},
    )
    assert ok.probability == 1.0
    # Null probabilities (unavailable responses) remain valid.
    unavailable = PredictResponse(**{**base, "status": "unavailable"})
    assert unavailable.probability is None
