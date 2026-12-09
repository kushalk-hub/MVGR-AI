"""Request/response models for persistent analysis history.

The stored prediction is the exact ``/api/predict`` response the pipeline
produced, so the detail endpoint can re-serve it without recomputing anything.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from backend.schemas.predict import EvidenceSummary, GraphView, PredictResponse


class AnalysisCreateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    task: str
    model: str = "multi"


class AnalysisSummary(BaseModel):
    id: str
    created_at: str
    task: str
    status: str
    processing_status: str
    label: str | None = None
    positive_class: str
    probability: float | None = None
    word_count: int | None = None
    preview: str
    text_sha256: str
    has_graph: bool
    has_evidence: bool
    graph_reason: str | None = None
    evidence_reason: str | None = None


class AnalysisDetail(AnalysisSummary):
    text: str
    prediction: PredictResponse
    graphs: list[GraphView] = Field(default_factory=list)
    evidence: EvidenceSummary | None = None


class AnalysisListResponse(BaseModel):
    items: list[AnalysisDetail] = Field(default_factory=list)
    total: int


class AnalysisGraphResponse(BaseModel):
    analysis_id: str
    graphs: list[GraphView] = Field(default_factory=list)
    reason: str | None = None


class AnalysisEvidenceResponse(BaseModel):
    analysis_id: str
    evidence: EvidenceSummary | None = None
    reason: str | None = None


class DeleteAnalysisResponse(BaseModel):
    deleted: bool
    id: str


__all__ = [
    "AnalysisCreateRequest",
    "AnalysisDetail",
    "AnalysisEvidenceResponse",
    "AnalysisGraphResponse",
    "AnalysisListResponse",
    "AnalysisSummary",
    "DeleteAnalysisResponse",
]
