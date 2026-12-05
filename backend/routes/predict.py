"""Task-aware prediction endpoints under ``/api``.

These endpoints complement, and do not modify, the contract-report API under
``/v1``. They are deliberately honest: an unavailable model returns
``status="unavailable"`` with the missing artifacts listed.
"""

from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException

from backend.schemas import (
    ApiHealthResponse,
    ApiModelsResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    PredictRequest,
    PredictResponse,
)
from backend.services import health_info, models_info, predict_text
from backend.services.tasks import TASK_ORDER, task_spec

router = APIRouter(prefix="/api", tags=["prediction"])


def max_chars() -> int:
    try:
        return int(os.environ.get("MVGR_API_MAX_TEXT_CHARS", "50000"))
    except ValueError:
        return 50_000


def _validate_task(task: str) -> str:
    try:
        return task_spec(task).name
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"invalid task {task!r}; expected one of {', '.join(TASK_ORDER)}",
        ) from exc


def _error_payload(task: str, reason: str, item_id: str | None = None) -> dict:
    payload = {
        "status": "error",
        "task": task,
        "classes": [],
        "positive_class": "",
        "label": None,
        "predicted_class": None,
        "probabilities": None,
        "fusion": None,
        "reason": reason,
        "missing_artifacts": [],
        "artifacts": [],
        "timing_ms": None,
    }
    if item_id is not None:
        payload["id"] = item_id
    return payload


@router.get("/health", response_model=ApiHealthResponse)
def api_health() -> dict:
    return health_info()


@router.get("/models", response_model=ApiModelsResponse)
def api_models() -> dict:
    return models_info()


@router.post("/predict", response_model=PredictResponse)
def api_predict(request: PredictRequest) -> dict:
    task = _validate_task(request.task)
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="text must not be blank")
    if len(request.text) > max_chars():
        raise HTTPException(
            status_code=413,
            detail=f"text exceeds MVGR_API_MAX_TEXT_CHARS={max_chars()}",
        )
    try:
        return predict_text(request.text, task, request.model)
    except Exception as exc:  # noqa: BLE001 - reported, never fabricated
        raise HTTPException(
            status_code=500,
            detail=f"prediction failed: {type(exc).__name__}: {exc}",
        ) from exc


@router.post("/predict/batch", response_model=BatchPredictResponse)
def api_predict_batch(request: BatchPredictRequest) -> dict:
    results: list[dict] = []
    for item in request.items:
        try:
            task = task_spec(item.task).name
        except ValueError:
            results.append(
                _error_payload(
                    item.task,
                    f"invalid task {item.task!r}; expected one of {', '.join(TASK_ORDER)}",
                    item.id,
                )
            )
            continue
        if not item.text.strip():
            results.append(_error_payload(task, "text must not be blank", item.id))
            continue
        if len(item.text) > max_chars():
            results.append(
                _error_payload(
                    task,
                    f"text exceeds MVGR_API_MAX_TEXT_CHARS={max_chars()}",
                    item.id,
                )
            )
            continue
        try:
            result = predict_text(item.text, task, request.model)
        except Exception as exc:  # noqa: BLE001 - isolated per item
            result = _error_payload(
                task, f"prediction failed: {type(exc).__name__}: {exc}", item.id
            )
        else:
            result["id"] = item.id
        results.append(result)
    return {"results": results}


__all__ = ["max_chars", "router"]
