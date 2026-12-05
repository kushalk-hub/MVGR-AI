"""Backend services: model-bundle loading, report assembly and prediction."""

from backend.services.analysis import BASE_LIMITATIONS, analyze, health
from backend.services.model_bundle import ModelBundle, bundle_root, load_bundle
from backend.services.prediction import (
    fusion_info,
    health_info,
    inference_enabled,
    models_info,
    predict_text,
    preflight,
)
from backend.services.tasks import FUSION, TASK_ORDER, TASKS, FusionSpec, TaskSpec

__all__ = [
    "BASE_LIMITATIONS",
    "FUSION",
    "TASKS",
    "TASK_ORDER",
    "FusionSpec",
    "ModelBundle",
    "TaskSpec",
    "analyze",
    "bundle_root",
    "fusion_info",
    "health",
    "health_info",
    "inference_enabled",
    "load_bundle",
    "models_info",
    "predict_text",
    "preflight",
]
