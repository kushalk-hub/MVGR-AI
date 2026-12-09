"""Persistent analysis history endpoints under ``/api/analyses``.

Creation runs the real prediction once and persists the exact response plus its
graph/evidence tables. Reads never recompute features. Deletion is gated by the
optional ``MVGR_ADMIN_TOKEN`` environment variable because the project has no
user/authentication system yet.
"""

from __future__ import annotations

import hmac
import os

from fastapi import APIRouter, Header, HTTPException, Query

from backend.schemas import (
    AnalysisCreateRequest,
    AnalysisDetail,
    AnalysisEvidenceResponse,
    AnalysisGraphResponse,
    AnalysisListResponse,
    DeleteAnalysisResponse,
)
from backend.services import predict_text
from backend.services.tasks import TASK_ORDER, task_spec
from backend.storage import (
    delete_analysis,
    get_analysis,
    get_evidence,
    get_graphs,
    list_analyses,
    save_analysis,
)

router = APIRouter(prefix="/api/analyses", tags=["analyses"])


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


@router.post("", response_model=AnalysisDetail, status_code=201)
def create_analysis(request: AnalysisCreateRequest) -> dict:
    task = _validate_task(request.task)
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="text must not be blank")
    if len(request.text) > max_chars():
        raise HTTPException(
            status_code=413,
            detail=f"text exceeds MVGR_API_MAX_TEXT_CHARS={max_chars()}",
        )
    try:
        prediction = predict_text(request.text, task, request.model)
    except Exception as exc:  # noqa: BLE001 - reported, never fabricated
        raise HTTPException(
            status_code=500,
            detail=f"analysis failed: {type(exc).__name__}: {exc}",
        ) from exc
    try:
        return save_analysis(
            text=request.text,
            task=task,
            model=request.model,
            prediction=prediction,
        )
    except Exception as exc:  # noqa: BLE001 - never report an unsaved analysis
        raise HTTPException(
            status_code=500,
            detail=(
                "analysis was computed but could not be persisted: "
                f"{type(exc).__name__}: {exc}"
            ),
        ) from exc


@router.get("", response_model=AnalysisListResponse)
def get_analyses(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict:
    return list_analyses(limit=limit, offset=offset)


@router.get("/{analysis_id}", response_model=AnalysisDetail)
def get_single_analysis(analysis_id: str) -> dict:
    detail = get_analysis(analysis_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"analysis {analysis_id!r} not found")
    return detail


@router.get("/{analysis_id}/graph", response_model=AnalysisGraphResponse)
def get_analysis_graph(analysis_id: str) -> dict:
    result = get_graphs(analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"analysis {analysis_id!r} not found")
    return result


@router.get("/{analysis_id}/evidence", response_model=AnalysisEvidenceResponse)
def get_analysis_evidence(analysis_id: str) -> dict:
    result = get_evidence(analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"analysis {analysis_id!r} not found")
    return result


@router.delete("/{analysis_id}", response_model=DeleteAnalysisResponse)
def delete_single_analysis(
    analysis_id: str,
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
) -> dict:
    configured = os.environ.get("MVGR_ADMIN_TOKEN", "").strip()
    if not configured:
        raise HTTPException(
            status_code=403,
            detail=(
                "Deletion is disabled because MVGR_ADMIN_TOKEN is not configured on "
                "the backend."
            ),
        )
    if not x_admin_token or not hmac.compare_digest(x_admin_token, configured):
        raise HTTPException(status_code=403, detail="invalid admin token")
    result = delete_analysis(analysis_id)
    if not result.deleted:
        raise HTTPException(status_code=404, detail=f"analysis {analysis_id!r} not found")
    return {"deleted": True, "id": analysis_id}


__all__ = ["max_chars", "router"]
