"""Mocked API tests for the persistent /api/analyses endpoints.

These tests never load a model and never run real inference. The prediction
service is monkeypatched, so the persistence layer is verified in isolation:
create -> read -> list -> graph -> evidence -> delete, plus error handling.
"""

from __future__ import annotations

import hashlib

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

TEXT = (
    "The rapid advancement of artificial intelligence has transformed the modern "
    "landscape and its effects are still being studied across many industries."
)

ANALYSIS_ID_PREFIX = "AN-"


def _prediction() -> dict:
    return {
        "status": "ok",
        "task": "task2",
        "classes": ["human_produced_paraphrase", "ai_produced_paraphrase"],
        "positive_class": "ai_produced_paraphrase",
        "label": "ai_produced_paraphrase",
        "predicted_class": "ai_produced_paraphrase",
        "probabilities": {"human_produced_paraphrase": 0.12, "ai_produced_paraphrase": 0.88},
        "probability": 0.88,
        "family_probabilities": {"deterministic": 0.3, "gnn_v1": 0.4, "gnn_v2": 0.5},
        "architecture": "multi",
        "fusion": {
            "candidate": "multi",
            "rule": "final",
            "families": ["deterministic", "gnn_v1", "gnn_v2"],
            "weights": [0.5, 0.25, 0.25],
            "threshold": 0.5,
            "stack_coef": None,
            "stack_intercept": None,
        },
        "reason": "",
        "missing_artifacts": [],
        "artifacts": [],
        "timing_ms": 12.5,
        "graphs": [
            {
                "view": "lexical",
                "graph_spec_version": "graph.v1",
                "nodes": [
                    {
                        "node_id": 0,
                        "token": "artificial",
                        "node_type": "content",
                        "position": 0,
                        "sentence_index": 0,
                        "is_stopword": False,
                    }
                ],
                "edges": [
                    {
                        "source": 0,
                        "target": 0,
                        "edge_type": "cooccurrence",
                        "weight": 1.0,
                        "directed": False,
                        "distance": 0,
                        "dependency": None,
                        "sentence_index": 0,
                    }
                ],
                "empty": False,
                "truncated": False,
            }
        ],
        "graph_reason": None,
        "evidence": {
            "fingerprint": {
                "status": "available",
                "sha256": hashlib.sha256(TEXT.encode("utf-8")).hexdigest(),
                "sha256_note": "Exact SHA-256 text hash; it identifies this input text, not its author.",
                "hash_algorithm": "SHA-256",
                "characters": len(TEXT),
                "words": 19,
                "sentences": 2,
                "groups": [
                    {
                        "name": "Stylometric",
                        "description": "Statistical writing characteristics.",
                        "status": "available",
                        "reason": "",
                        "features": [
                            {"name": "vocab_total_words", "label": "Total words", "value": 19.0}
                        ],
                    }
                ],
                "reference_index": {
                    "label": "Reference matching",
                    "status": "unavailable",
                    "reason": (
                        "Reference matching is unavailable: no train-only reference fingerprint "
                        "index is configured."
                    ),
                },
            },
            "watermark": {
                "feature_extraction": {
                    "status": "available",
                    "provider": "unigram_greenlist",
                    "reason": "",
                    "features": [
                        {"name": "watermark_z_score", "label": "Green-list z-score", "value": 5.0}
                    ],
                },
                "detection": {
                    "status": "not_detected",
                    "provider": "unigram_greenlist",
                    "detected": False,
                    "confidence": None,
                    "key_configured": True,
                    "details": "No green-list bias detected (z=2.00).",
                    "note": (
                        "Watermark verification is only meaningful for a specific scheme and key. A "
                        "not-detected result concerns the tested scheme only."
                    ),
                },
                "thresholds": {
                    "gamma": 0.25,
                    "window": 1,
                    "hash_seed": 0,
                    "z_threshold": 4.0,
                    "p_value_threshold": 1e-05,
                    "min_tokens": 20,
                },
            },
            "limitations": ["SHA-256 is an exact hash of the input text; it is not author identification."],
        },
        "evidence_reason": None,
        "word_count": 19,
        "minimum_supported_words": None,
    }


def _create(text: str = TEXT) -> tuple:
    response = client.post(
        "/api/analyses",
        json={"text": text, "task": "task2", "model": "multi"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_create_analysis_persists_and_returns_stable_id(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MVGR_DB_PATH", str(tmp_path / "mvgr_analyses.db"))
    monkeypatch.setattr(
        "backend.routes.analyses.predict_text",
        lambda text, task, model="multi": _prediction(),
    )

    body = _create()

    assert body["id"].startswith(ANALYSIS_ID_PREFIX)
    assert body["id"].count("-") >= 2
    assert body["status"] == "ok"
    assert body["prediction"]["status"] == "ok"
    assert body["text"] == TEXT
    assert body["graphs"], "the persisted detail must re-expose the stored graph"


def test_create_analysis_is_persisted_once_and_readable(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MVGR_DB_PATH", str(tmp_path / "mvgr_analyses.db"))
    monkeypatch.setattr(
        "backend.routes.analyses.predict_text",
        lambda text, task, model="multi": _prediction(),
    )

    first = _create()
    second = _create()

    assert first["id"] != second["id"]

    fetched = client.get(f"/api/analyses/{first['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["id"] == first["id"]

    listing = client.get("/api/analyses?limit=25&offset=0")
    assert listing.status_code == 200
    payload = listing.json()
    assert payload["total"] >= 2
    assert any(item["id"] == first["id"] for item in payload["items"])


def test_analysis_graph_and_evidence_endpoints(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MVGR_DB_PATH", str(tmp_path / "mvgr_analyses.db"))
    monkeypatch.setattr(
        "backend.routes.analyses.predict_text",
        lambda text, task, model="multi": _prediction(),
    )

    created = _create()

    graph_response = client.get(f"/api/analyses/{created['id']}/graph")
    assert graph_response.status_code == 200
    assert graph_response.json()["analysis_id"] == created["id"]
    assert len(graph_response.json()["graphs"]) == 1

    evidence_response = client.get(f"/api/analyses/{created['id']}/evidence")
    assert evidence_response.status_code == 200
    evidence = evidence_response.json()
    assert evidence["analysis_id"] == created["id"]
    assert evidence["evidence"]["fingerprint"]["status"] == "available"
    assert evidence["evidence"]["watermark"]["detection"]["status"] == "not_detected"
    assert evidence["evidence"]["watermark"]["thresholds"]["z_threshold"] == 4.0

    missing_graph = client.get("/api/analyses/AN-1999-DOES-NOT-EXIST/graph")
    assert missing_graph.status_code == 404
    missing_evidence = client.get("/api/analyses/AN-1999-DOES-NOT-EXIST/evidence")
    assert missing_evidence.status_code == 404


def test_analysis_deletion_requires_admin_token(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MVGR_DB_PATH", str(tmp_path / "mvgr_analyses.db"))
    monkeypatch.setattr(
        "backend.routes.analyses.predict_text",
        lambda text, task, model="multi": _prediction(),
    )
    created = _create()
    analysis_id = created["id"]

    monkeypatch.setenv("MVGR_ADMIN_TOKEN", "test-admin-token")
    denied = client.delete(f"/api/analyses/{analysis_id}")
    assert denied.status_code == 403

    denied = client.delete(
        f"/api/analyses/{analysis_id}", headers={"X-Admin-Token": "wrong-token"}
    )
    assert denied.status_code == 403

    deleted = client.delete(
        f"/api/analyses/{analysis_id}", headers={"X-Admin-Token": "test-admin-token"}
    )
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    gone = client.get(f"/api/analyses/{analysis_id}")
    assert gone.status_code == 404


def test_analysis_deletion_is_disabled_without_admin_token(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MVGR_DB_PATH", str(tmp_path / "mvgr_analyses.db"))
    monkeypatch.setattr(
        "backend.routes.analyses.predict_text",
        lambda text, task, model="multi": _prediction(),
    )
    created = _create()

    monkeypatch.delenv("MVGR_ADMIN_TOKEN", raising=False)
    deleted = client.delete(f"/api/analyses/{created['id']}")
    assert deleted.status_code == 403


def test_create_analysis_failure_does_not_persist(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MVGR_DB_PATH", str(tmp_path / "mvgr_analyses.db"))
    monkeypatch.setattr(
        "backend.routes.analyses.predict_text",
        lambda text, task, model="multi": (_ for _ in ()).throw(RuntimeError("boom")),
    )

    response = client.post("/api/analyses", json={"text": TEXT, "task": "task2", "model": "multi"})
    assert response.status_code == 500

    listing = client.get("/api/analyses?limit=25&offset=0")
    assert listing.status_code == 200
    assert listing.json()["total"] == 0
