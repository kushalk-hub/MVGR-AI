"""Request/response models for the ``/api`` prediction endpoints.

Probabilities are nullable on purpose. When no verified model can score the
text the response reports ``status="unavailable"`` and leaves probabilities
unset; it never substitutes a demo heuristic or a fabricated score.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

TASK_CHOICES = ("task1", "task2", "task5", "biscope_ai_only")
MAX_TEXT_CHARS = 50_000
MAX_BATCH_ITEMS = 64


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    task: str = Field(..., description=f"one of {', '.join(TASK_CHOICES)}")
    model: str = Field(default="multi", description="fusion model selector")


class BatchPredictItem(BaseModel):
    id: str | None = Field(default=None, max_length=128)
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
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


class PredictResponse(BaseModel):
    status: str
    task: str
    classes: list[str]
    positive_class: str
    label: str | None = None
    predicted_class: str | None = None
    probabilities: dict[str, float] | None = None
    probability: float | None = None
    family_probabilities: dict[str, float] | None = None
    architecture: str | None = None
    fusion: FusionInfo | None = None
    reason: str
    missing_artifacts: list[str] = Field(default_factory=list)
    artifacts: list[ArtifactStatus] = Field(default_factory=list)
    timing_ms: float | None = None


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
    "FusionInfo",
    "PredictRequest",
    "PredictResponse",
]
