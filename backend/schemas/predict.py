"""Request/response models for the ``/api`` prediction endpoints.

Probabilities are nullable on purpose. When no verified model can score the
text the response reports ``status="unavailable"`` and leaves probabilities
unset; it never substitutes a demo heuristic or a fabricated score.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field

TASK_CHOICES = ("task1", "task2", "task5", "biscope_ai_only")
MAX_TEXT_CHARS = 50_000
MAX_BATCH_ITEMS = 64

# Probabilities emitted by the API must be valid probabilities. The real
# pipeline is bounded by construction; this constraint turns a defective
# pipeline (e.g. p > 1) into an honest 500 instead of a 200 response with
# out-of-range class probabilities.
Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class PredictRequest(BaseModel):
    # No schema-level max_length: the route enforces MVGR_API_MAX_TEXT_CHARS
    # and returns a clean 413 (single) / per-item error (batch) for oversized
    # text. A schema cap here would pre-empt that with a generic 422.
    text: str = Field(..., min_length=1)
    task: str = Field(..., description=f"one of {', '.join(TASK_CHOICES)}")
    model: str = Field(default="multi", description="fusion model selector")


class BatchPredictItem(BaseModel):
    id: str | None = Field(default=None, max_length=128)
    text: str = Field(..., min_length=1)
    task: str = Field(..., description=f"one of {', '.join(TASK_CHOICES)}")


class BatchPredictRequest(BaseModel):
    items: list[BatchPredictItem] = Field(..., min_length=1, max_length=MAX_BATCH_ITEMS)
    model: str = Field(default="multi")


class FusionInfo(BaseModel):
    candidate: str
    rule: str
    families: list[str]
    weights: list[float]
    threshold: float
    stack_coef: list[float] | None = None
    stack_intercept: float | None = None


class ArtifactStatus(BaseModel):
    name: str
    path: str
    role: str
    present: bool
    compatible: bool = True
    note: str = ""


class GraphNode(BaseModel):
    node_id: int
    token: str
    node_type: str
    position: int
    sentence_index: int
    is_stopword: bool
    pos: str | None = None


class GraphEdge(BaseModel):
    source: int
    target: int
    edge_type: str
    weight: float
    directed: bool
    distance: int
    dependency: str | None = None
    sentence_index: int | None = None


class GraphView(BaseModel):
    view: str
    graph_spec_version: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    empty: bool
    truncated: bool


class EvidenceFeature(BaseModel):
    name: str
    label: str
    value: float | None = None


class EvidenceFeatureGroup(BaseModel):
    name: str
    description: str = ""
    status: str
    reason: str = ""
    features: list[EvidenceFeature] = Field(default_factory=list)


class ReferenceIndexInfo(BaseModel):
    label: str = "Reference matching"
    status: str
    reason: str = ""


class FingerprintEvidence(BaseModel):
    status: str
    sha256: str
    sha256_note: str = ""
    hash_algorithm: str = "SHA-256"
    characters: int
    words: int
    sentences: int
    groups: list[EvidenceFeatureGroup] = Field(default_factory=list)
    reference_index: ReferenceIndexInfo


class WatermarkFeatureExtraction(BaseModel):
    status: str
    provider: str
    reason: str = ""
    features: list[EvidenceFeature] = Field(default_factory=list)


class WatermarkDetection(BaseModel):
    status: str
    provider: str
    detected: bool | None = None
    confidence: Probability | None = None
    key_configured: bool = False
    details: str = ""
    note: str = ""


class WatermarkEvidence(BaseModel):
    feature_extraction: WatermarkFeatureExtraction
    detection: WatermarkDetection
    thresholds: dict[str, float | int] = Field(default_factory=dict)


class EvidenceSummary(BaseModel):
    fingerprint: FingerprintEvidence
    watermark: WatermarkEvidence
    limitations: list[str] = Field(default_factory=list)


class PredictResponse(BaseModel):
    status: str
    task: str
    classes: list[str]
    positive_class: str
    label: str | None = None
    predicted_class: str | None = None
    probabilities: dict[str, Probability] | None = None
    probability: Probability | None = None
    family_probabilities: dict[str, Probability] | None = None
    architecture: str | None = None
    fusion: FusionInfo | None = None
    reason: str
    missing_artifacts: list[str] = Field(default_factory=list)
    artifacts: list[ArtifactStatus] = Field(default_factory=list)
    timing_ms: float | None = None
    graphs: list[GraphView] | None = None
    graph_reason: str | None = None
    evidence: EvidenceSummary | None = None
    evidence_reason: str | None = None
    word_count: int | None = None
    minimum_supported_words: int | None = None


class BatchPredictResult(PredictResponse):
    id: str | None = None


class BatchPredictResponse(BaseModel):
    results: list[BatchPredictResult]


class ApiHealthResponse(BaseModel):
    status: str
    inference_enabled: bool
    model_available: bool
    tasks_available: int
    tasks: list[str]
    reason: str


class ApiTaskInfo(BaseModel):
    task: str
    classes: list[str]
    positive_class: str
    available: bool
    fusion: FusionInfo
    missing_artifacts: list[str]


class ApiModelsResponse(BaseModel):
    inference_enabled: bool
    model_available: bool
    tasks: list[ApiTaskInfo]
    reason: str


__all__ = [
    "MAX_BATCH_ITEMS",
    "MAX_TEXT_CHARS",
    "TASK_CHOICES",
    "ApiHealthResponse",
    "ApiModelsResponse",
    "ApiTaskInfo",
    "ArtifactStatus",
    "BatchPredictItem",
    "BatchPredictRequest",
    "BatchPredictResponse",
    "BatchPredictResult",
    "EvidenceFeature",
    "EvidenceFeatureGroup",
    "EvidenceSummary",
    "FingerprintEvidence",
    "FusionInfo",
    "GraphEdge",
    "GraphNode",
    "GraphView",
    "PredictRequest",
    "PredictResponse",
    "ReferenceIndexInfo",
    "WatermarkDetection",
    "WatermarkEvidence",
    "WatermarkFeatureExtraction",
]
