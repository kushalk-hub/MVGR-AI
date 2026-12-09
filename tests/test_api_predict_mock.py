"""Mocked API/connectivity tests for the task-aware /api prediction routes.

These tests never load a model and never run real inference. The prediction
service is monkeypatched for success/error paths; the default path asserts the
honest "unavailable" contract.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.tasks import FUSION, TASK_ORDER, TASKS

client = TestClient(app)


def _ok_payload(task: str = "task1", text: str = "hello", model: str = "multi") -> dict:
    classes = ["human_produced_paraphrase", "llm_produced_paraphrase"]
    return {
        "status": "ok",
        "task": task,
        "classes": classes,
        "positive_class": classes[1],
        "label": classes[1],
        "predicted_class": classes[1],
        "probabilities": {classes[0]: 0.25, classes[1]: 0.75},
        "fusion": {
            "candidate": FUSION[task].candidate,
            "rule": FUSION[task].rule,
            "families": list(FUSION[task].families),
            "weights": list(FUSION[task].weights),
            "threshold": FUSION[task].threshold,
            "stack_coef": None,
            "stack_intercept": None,
        },
        "reason": "mocked success for connectivity testing",
        "missing_artifacts": [],
        "artifacts": [],
        "timing_ms": 12.5,
    }


def test_api_health_reports_degraded_without_model(monkeypatch):
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "0")
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["tasks"] == list(TASK_ORDER)
    assert body["model_available"] is False
    assert body["inference_enabled"] is False
    assert "MVGR_ENABLE_INFERENCE=0" in body["reason"]


def test_api_models_lists_every_task_and_missing_artifacts(monkeypatch):
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "0")
    response = client.get("/api/models")
    assert response.status_code == 200
    body = response.json()
    assert body["model_available"] is False
    assert body["inference_enabled"] is False
    assert [item["task"] for item in body["tasks"]] == list(TASK_ORDER)
    for item in body["tasks"]:
        assert item["fusion"]["candidate"] == FUSION[item["task"]].candidate
        assert item["fusion"]["threshold"] == FUSION[item["task"]].threshold
        assert item["available"] is False
        # The strict-split deployment bundles are present; inference is only gated.
        assert item["missing_artifacts"] == []


def test_api_health_and_models_report_real_inference_available_when_enabled(monkeypatch):
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "1")
    health = client.get("/api/health").json()
    assert health["inference_enabled"] is True
    assert health["model_available"] is True
    assert health["tasks_available"] == len(TASK_ORDER)
    assert health["status"] == "ok"
    models = client.get("/api/models").json()
    assert models["model_available"] is True
    assert len(models["tasks"]) == len(TASK_ORDER)
    for item in models["tasks"]:
        assert item["available"] is True
        assert item["missing_artifacts"] == []


def test_predict_empty_text_is_rejected():
    assert client.post("/api/predict", json={"text": "", "task": "task1"}).status_code == 422
    blank = client.post("/api/predict", json={"text": "   ", "task": "task1"})
    assert blank.status_code == 422
    assert "blank" in blank.json()["detail"]


def test_predict_invalid_task_is_rejected():
    response = client.post("/api/predict", json={"text": "some text", "task": "task9"})
    assert response.status_code == 422
    assert "invalid task" in response.json()["detail"]


def test_predict_oversized_text_is_rejected(monkeypatch):
    monkeypatch.setenv("MVGR_API_MAX_TEXT_CHARS", "10")
    response = client.post("/api/predict", json={"text": "x" * 11, "task": "task1"})
    assert response.status_code == 413


def test_predict_unavailable_has_no_probabilities_or_timing(monkeypatch):
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "0")
    response = client.post(
        "/api/predict",
        json={"text": "A neutral sentence long enough to pass validation.", "task": "task1"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "unavailable"
    assert body["probabilities"] is None
    assert body["label"] is None
    assert body["timing_ms"] is None
    assert body["fusion"]["candidate"] == "deterministic+gnn_v2"
    # Inference is switched off; nothing is missing either.
    assert body["missing_artifacts"] == []
    assert "MVGR_ENABLE_INFERENCE=0" in body["reason"]


def test_predict_rejects_non_fusion_model_selector():
    response = client.post(
        "/api/predict",
        json={"text": "Some text.", "task": "task2", "model": "lex"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "unavailable"
    assert body["probabilities"] is None
    assert "not enabled" in body["reason"]


def test_predict_real_inference_success_contract(monkeypatch):
    class _StubPipeline:
        def __init__(self) -> None:
            pass

        def predict(self, task: str, text: str) -> dict:
            spec = FUSION[task]
            return {
                "task": task,
                "label": 1,
                "probability": 0.81,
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
                "class_names": ["human_produced_paraphrase", "llm_produced_paraphrase"],
            }

    monkeypatch.setattr("backend.services.prediction.RealInferencePipeline", _StubPipeline)
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "1")
    response = client.post("/api/predict", json={"text": "Some text.", "task": "task1"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["probabilities"] is not None
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-9
    assert body["probability"] == 0.81
    assert body["label"] == body["predicted_class"]
    assert body["family_probabilities"] is not None
    assert body["architecture"] == "deterministic+gnn_v2"
    assert body["missing_artifacts"] == []
    assert body["timing_ms"] is not None


def test_task2_short_text_insufficient_evidence_is_configurable_and_has_no_label(monkeypatch):
    class _StubPipeline:
        def predict(self, task: str, text: str) -> dict:
            raise AssertionError("short text should be abstained before model scoring")

    monkeypatch.setattr("backend.services.prediction._get_pipeline", lambda: _StubPipeline())
    monkeypatch.setattr("backend.services.prediction._graph_evidence", lambda task, text: [])
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "1")
    monkeypatch.setenv("MVGR_TASK2_INSUFFICIENT_EVIDENCE_ENABLED", "1")
    monkeypatch.setenv("MVGR_TASK2_MINIMUM_SUPPORTED_WORDS", "16")

    response = client.post(
        "/api/predict",
        json={
            "text": (
                "one two three four five six seven eight nine ten eleven twelve "
                "thirteen fourteen fifteen"
            ),
            "task": "task2",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "insufficient_evidence"
    assert body["reason"] == "text_too_short"
    assert body["word_count"] == 15
    assert body["minimum_supported_words"] == 16
    assert body["label"] is None
    assert body["predicted_class"] is None
    assert body["probabilities"] is None
    assert body["probability"] is None
    assert body["family_probabilities"] is None


def test_task2_insufficient_evidence_boundary_and_other_tasks_are_unchanged(monkeypatch):
    class _StubPipeline:
        def predict(self, task: str, text: str) -> dict:
            spec = FUSION[task]
            return {
                "label": 1,
                "probability": 0.81,
                "candidate": spec.candidate,
                "families": {family: 0.5 for family in spec.families},
                "class_names": list(TASKS[task].class_names),
            }

    monkeypatch.setattr("backend.services.prediction._get_pipeline", lambda: _StubPipeline())
    monkeypatch.setattr("backend.services.prediction._graph_evidence", lambda task, text: [])
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "1")
    monkeypatch.setenv("MVGR_TASK2_INSUFFICIENT_EVIDENCE_ENABLED", "1")
    monkeypatch.setenv("MVGR_TASK2_MINIMUM_SUPPORTED_WORDS", "16")
    sixteen = (
        "one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen"
    )

    accepted = client.post("/api/predict", json={"text": sixteen, "task": "task2"}).json()
    other_tasks = {
        task: client.post(
            "/api/predict", json={"text": "one two three", "task": task}
        ).json()
        for task in ("task1", "task5", "biscope_ai_only")
    }

    assert accepted["status"] == "ok"
    assert accepted["probability"] == 0.81
    for task, response in other_tasks.items():
        assert response["status"] == "ok", task
        assert response["label"] == TASKS[task].class_names[1], task


def test_task2_short_text_policy_is_disabled_by_default(monkeypatch):
    class _StubPipeline:
        def predict(self, task: str, text: str) -> dict:
            spec = FUSION[task]
            return {
                "label": 0,
                "probability": 0.2,
                "candidate": spec.candidate,
                "families": {family: 0.2 for family in spec.families},
                "class_names": list(TASKS[task].class_names),
            }

    monkeypatch.setattr("backend.services.prediction._get_pipeline", lambda: _StubPipeline())
    monkeypatch.setattr("backend.services.prediction._graph_evidence", lambda task, text: [])
    monkeypatch.setenv("MVGR_ENABLE_INFERENCE", "1")
    monkeypatch.delenv("MVGR_TASK2_INSUFFICIENT_EVIDENCE_ENABLED", raising=False)

    response = client.post(
        "/api/predict", json={"text": "This is only five short words.", "task": "task2"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["label"] == "human_original"


def test_predict_mocked_success_contract(monkeypatch):
    monkeypatch.setattr(
        "backend.routes.predict.predict_text",
        lambda text, task, model="multi": _ok_payload(task),
    )
    response = client.post("/api/predict", json={"text": "Some text.", "task": "task1"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["task"] == "task1"
    assert set(body["probabilities"]) == {
        "human_produced_paraphrase",
        "llm_produced_paraphrase",
    }
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-9
    assert body["label"] == body["predicted_class"]
    assert body["timing_ms"] == 12.5


def test_batch_preserves_order_and_isolates_item_errors(monkeypatch):
    def fake_predict(text: str, task: str, model: str = "multi") -> dict:
        return _ok_payload(task, text, model)

    monkeypatch.setattr("backend.routes.predict.predict_text", fake_predict)
    payload = {
        "items": [
            {"id": "a", "text": "First text.", "task": "task1"},
            {"id": "b", "text": "Second text.", "task": "task9"},
            {"id": "c", "text": "   ", "task": "task2"},
            {"id": "d", "text": "Third text.", "task": "task5"},
        ]
    }
    response = client.post("/api/predict/batch", json=payload)
    assert response.status_code == 200
    results = response.json()["results"]
    assert [item["id"] for item in results] == ["a", "b", "c", "d"]
    assert results[0]["status"] == "ok"
    assert results[1]["status"] == "error"
    assert "invalid task" in results[1]["reason"]
    assert results[2]["status"] == "error"
    assert "blank" in results[2]["reason"]
    assert results[3]["status"] == "ok"
    assert results[3]["task"] == "task5"


def test_batch_rejects_empty_items():
    response = client.post("/api/predict/batch", json={"items": []})
    assert response.status_code == 422


def test_predict_backend_exception_is_honest_500(monkeypatch):
    def boom(text: str, task: str, model: str = "multi") -> dict:
        raise RuntimeError("simulated failure")

    monkeypatch.setattr("backend.routes.predict.predict_text", boom)
    response = client.post("/api/predict", json={"text": "Some text.", "task": "task1"})
    assert response.status_code == 500
    assert "simulated failure" in response.json()["detail"]


def test_batch_backend_exception_is_isolated(monkeypatch):
    def boom(text: str, task: str, model: str = "multi") -> dict:
        raise RuntimeError("simulated failure")

    monkeypatch.setattr("backend.routes.predict.predict_text", boom)
    response = client.post(
        "/api/predict/batch",
        json={"items": [{"id": "x", "text": "Some text.", "task": "task1"}]},
    )
    assert response.status_code == 200
    body = response.json()["results"][0]
    assert body["status"] == "error"
    assert "simulated failure" in body["reason"]
