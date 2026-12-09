"""Gated online prediction service.

This module never invents a prediction. It preflights the finalized fusion
artifacts, reports exactly what is missing, and returns ``status="unavailable"``
unless a verified model and its online adapter are both present.

The finalized fusion deterministic branch was refit per strict split but the
fitted estimator was not persisted. The shipped
``models/deterministic/best_model.pkl`` was trained on a different split, so it
is reported as incompatible and is never substituted.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.inference.artifacts import (
    DETERMINISTIC_DEPLOYMENT,
    GRAPH_BUILD_REPORT,
    GRAPH_CONFIG,
)
from backend.inference.pipeline import RealInferencePipeline
from backend.services.short_text_policy import short_text_insufficient_evidence
from backend.services.tasks import (
    TASK_ORDER,
    FusionSpec,
    TaskSpec,
    fusion_spec,
    task_spec,
)
from shared.paths import REPO_ROOT
from shared.preprocessing.text import word_count

GENERATED = REPO_ROOT / "reports" / "fusion" / "generated"
ESTIMATORS = GENERATED / "estimators"
V1_OUTER = GENERATED / "v1" / "outer"
V2_OUTER = GENERATED / "v2" / "outer"
V2_BUNDLES = GENERATED / "bundles" / "v2" / "outer"
FUSION_METRICS = GENERATED / "metrics" / "fusion_final_validation.json"
SHIPPED_DETERMINISTIC = REPO_ROOT / "models" / "deterministic" / "best_model.pkl"
VIEWS = ("lexical", "syntactic")

# The raw-text online adapters (deterministic feature bridge + GNN graph
# construction/scoring) are implemented in ``backend.inference`` on top of the
# finalized strict-split artifacts. The gate below still controls whether the
# endpoints may produce a real score.
ONLINE_ADAPTERS_IMPLEMENTED = True

_pipeline: RealInferencePipeline | None = None
_pipeline_lock = threading.Lock()


def _get_pipeline() -> RealInferencePipeline:
    """Lazy singleton: build the real online pipeline on first real prediction."""
    global _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            _pipeline = RealInferencePipeline()
        return _pipeline


def inference_enabled() -> bool:
    return os.environ.get("MVGR_ENABLE_INFERENCE", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _artifact(
    *,
    name: str,
    path: Path,
    role: str,
    present: bool,
    compatible: bool = True,
    note: str = "",
) -> dict[str, Any]:
    return {
        "name": name,
        "path": str(path),
        "role": role,
        "present": bool(present),
        "compatible": bool(compatible),
        "note": note,
    }


def _path_candidates(*paths: Path) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _deterministic_artifacts(task: str) -> list[dict[str, Any]]:
    deployment = DETERMINISTIC_DEPLOYMENT / task
    bundle = deployment / "bundle.pkl"
    artifacts = [
        _artifact(
            name=f"deterministic_fusion_estimator[{task}]",
            path=bundle,
            role="deterministic branch of the strict-split fusion",
            present=bundle.exists(),
            note=(
                "Strict-split deployment bundle (bundle.pkl + preprocessing.json + "
                "manifest.json) written by the authorized strict refit. The shipped "
                "models/deterministic/best_model.pkl is from a different split and is "
                "never used for the strict-split fusion."
            ),
        )
    ]
    for sidecar in ("preprocessing.json", "manifest.json", "validation_predictions.jsonl"):
        sidecar_path = deployment / sidecar
        artifacts.append(
            _artifact(
                name=f"deterministic_fusion_{task}_{sidecar}",
                path=sidecar_path,
                role="strict-split deterministic deployment sidecar",
                present=sidecar_path.exists(),
            )
        )
    if SHIPPED_DETERMINISTIC.exists():
        artifacts.append(
            _artifact(
                name="models/deterministic/best_model.pkl",
                path=SHIPPED_DETERMINISTIC,
                role="shipped deterministic model",
                present=True,
                compatible=False,
                note=(
                    "Present but incompatible: trained on a different split. "
                    "Refusing to use it for the strict-split fusion."
                ),
            )
        )
    return artifacts


def _gnn_v1_artifacts(task: str) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for view in VIEWS:
        checkpoint = V1_OUTER / "checkpoints" / f"fusion_v1_{task}_{view}_outer_s42.pt"
        vocabulary = V1_OUTER / "vocabularies" / f"{task}_{view}_vocab_aug.json"
        artifacts.append(
            _artifact(
                name=f"gnn_v1_checkpoint[{task}/{view}]",
                path=checkpoint,
                role="GNN v1 outer checkpoint",
                present=checkpoint.exists(),
            )
        )
        artifacts.append(
            _artifact(
                name=f"gnn_v1_vocabulary[{task}/{view}]",
                path=vocabulary,
                role="GNN v1 train-only vocabulary",
                present=vocabulary.exists(),
            )
        )
    return artifacts


def _gnn_v2_artifacts(task: str) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for view in VIEWS:
        checkpoint = V2_OUTER / "checkpoints" / f"fusion_v2_{task}_{view}_outer_s42.pt"
        bundle = V2_BUNDLES / "base" / task / f"{view}.pt"
        artifacts.append(
            _artifact(
                name=f"gnn_v2_checkpoint[{task}/{view}]",
                path=checkpoint,
                role="GNN v2 outer checkpoint",
                present=checkpoint.exists(),
            )
        )
        artifacts.append(
            _artifact(
                name=f"gnn_v2_bundle[{task}/{view}]",
                path=bundle,
                role="GNN v2 vocabulary/feature bundle",
                present=bundle.exists(),
            )
        )
    return artifacts


@dataclass(frozen=True)
class Preflight:
    task: TaskSpec
    fusion: FusionSpec
    artifacts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def missing(self) -> list[str]:
        return [
            item["name"]
            for item in self.artifacts
            if not item["present"]
        ]

    @property
    def available(self) -> bool:
        return not self.missing


def preflight(task: str) -> Preflight:
    task_spec(task)
    fusion = fusion_spec(task)
    artifacts: list[dict[str, Any]] = []
    if "deterministic" in fusion.families:
        artifacts.extend(_deterministic_artifacts(task))
    if "gnn_v1" in fusion.families:
        artifacts.extend(_gnn_v1_artifacts(task))
    if "gnn_v2" in fusion.families:
        artifacts.extend(_gnn_v2_artifacts(task))
    artifacts.append(
        _artifact(
            name="fusion_final_validation",
            path=FUSION_METRICS,
            role="finalized fusion weights and thresholds",
            present=FUSION_METRICS.exists(),
        )
    )
    return Preflight(task=task_spec(task), fusion=fusion, artifacts=artifacts)


def fusion_info(task: str) -> dict[str, Any]:
    spec = fusion_spec(task)
    return {
        "candidate": spec.candidate,
        "rule": spec.rule,
        "families": list(spec.families),
        "weights": list(spec.weights),
        "threshold": spec.threshold,
        "stack_coef": list(spec.stack_coef) or None,
        "stack_intercept": spec.stack_intercept,
    }


def _base_response(task: str, pre: Preflight) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "task": task,
        "classes": list(pre.task.class_names),
        "positive_class": pre.task.positive_name,
        "label": None,
        "predicted_class": None,
        "probabilities": None,
        "fusion": fusion_info(task),
        "reason": "",
        "missing_artifacts": pre.missing,
        "artifacts": pre.artifacts,
        "timing_ms": None,
        "probability": None,
        "family_probabilities": None,
        "architecture": None,
        "graphs": None,
        "graph_reason": None,
        "evidence": None,
        "evidence_reason": None,
    }


def _graph_evidence(task: str, text: str) -> list[dict[str, Any]]:
    """Build genuine configured graph views as optional evidence after scoring."""
    import json

    from graph_engine.graph_builder import build_graph
    from graph_model.graph_construction.builder import load_graph_config

    report = json.loads(GRAPH_BUILD_REPORT.read_text(encoding="utf-8"))
    graph_config = load_graph_config(str(GRAPH_CONFIG))
    views: list[dict[str, Any]] = []
    for view in VIEWS:
        manifest = report["manifests"][view]
        view_config = dict(graph_config["views"][view])
        view_config["shared_max_nodes"] = int(graph_config["shared"]["max_nodes"])
        record = build_graph(
            view,
            sample_id=f"inference:{task}",
            text=str(text),
            graph_build_id=str(manifest["graph_build_id"]),
            config_id=str(manifest["config_id"]),
            view_config=view_config,
            graph_spec_version=str(manifest["graph_spec_version"]),
        )
        views.append(
            {
                "view": view,
                "graph_spec_version": record["graph_spec_version"],
                "nodes": record["nodes"],
                "edges": record["edges"],
                "empty": record["empty"],
                "truncated": record["truncated"],
            }
        )
    return views


def predict_text(text: str, task: str, model: str = "multi") -> dict[str, Any]:
    """Score one text, or report exactly why scoring is unavailable."""
    task_spec(task)
    pre = preflight(task)
    response = _base_response(task, pre)

    if model != "multi":
        response["reason"] = (
            f"Model selector {model!r} is not enabled. The finalized fusion uses the "
            "multi-view model only."
        )
        return response

    if not inference_enabled():
        response["reason"] = (
            "Real inference is disabled (MVGR_ENABLE_INFERENCE=0). "
            "The endpoint reports artifact status only and produces no score."
        )
        return response

    if pre.missing:
        response["reason"] = (
            "Real inference is blocked because required finalized artifacts are "
            "missing or incompatible: " + ", ".join(pre.missing)
        )
        return response

    # Experimental Task 2 abstention. Disabled by default; when enabled it
    # returns no label or probabilities and never changes the trained model.
    short_text = short_text_insufficient_evidence(text, task)
    if short_text is not None:
        response.update(short_text)
        return response

    # Real online inference: raw text -> deterministic + GNN families -> fusion.
    pipeline = _get_pipeline()
    started = time.perf_counter()
    result = pipeline.predict(task, text)
    timing_ms = round((time.perf_counter() - started) * 1000, 3)
    # Graph visualization is optional evidence. A graph rendering failure must
    # never invalidate or alter a successful prediction or its fusion scores.
    try:
        graphs = _graph_evidence(task, text)
        graph_reason = None
    except Exception as exc:  # noqa: BLE001 - preserve successful inference
        graphs = None
        graph_reason = f"Graph evidence unavailable: {type(exc).__name__}: {exc}"

    spec = task_spec(task)
    predicted_index = int(result["label"])
    predicted_name = str(spec.class_names[predicted_index])
    probability = float(result["probability"])
    probabilities = {
        str(spec.class_names[1 - int(spec.positive_class)]): float(1.0 - probability),
        str(spec.class_names[int(spec.positive_class)]): float(probability),
    }
    response.update(
        {
            "status": "ok",
            "label": predicted_name,
            "predicted_class": predicted_name,
            "probabilities": probabilities,
            "probability": probability,
            "family_probabilities": {
                str(family): float(value) for family, value in result["families"].items()
            },
            "architecture": str(result["candidate"]),
            "reason": "",
            "missing_artifacts": [],
            "timing_ms": timing_ms,
            "graphs": graphs,
            "graph_reason": graph_reason,
            "evidence": result.get("evidence"),
            "evidence_reason": result.get("evidence_reason"),
            "word_count": word_count(text),
        }
    )
    return response


def health_info() -> dict[str, Any]:
    enabled = inference_enabled()
    preflights = [preflight(task) for task in TASK_ORDER]
    tasks_available = sum(1 for pre in preflights if pre.available)
    model_available = bool(
        enabled and ONLINE_ADAPTERS_IMPLEMENTED and tasks_available == len(TASK_ORDER)
    )
    if not enabled:
        reason = "Real inference is disabled (MVGR_ENABLE_INFERENCE=0)."
    elif tasks_available < len(TASK_ORDER):
        missing = sorted({name for pre in preflights for name in pre.missing})
        reason = "Required finalized artifacts are missing or incompatible: " + ", ".join(
            missing
        )
    elif ONLINE_ADAPTERS_IMPLEMENTED:
        reason = (
            "Real online inference is enabled; all finalized artifacts are present."
        )
    else:
        reason = (
            "Artifacts are present but online raw-text adapters are not implemented; "
            "no prediction can be produced."
        )
    return {
        "status": "ok" if model_available else "degraded",
        "inference_enabled": enabled,
        "model_available": model_available,
        "tasks_available": tasks_available,
        "tasks": list(TASK_ORDER),
        "reason": reason,
    }


def models_info() -> dict[str, Any]:
    enabled = inference_enabled()
    tasks: list[dict[str, Any]] = []
    for name in TASK_ORDER:
        pre = preflight(name)
        tasks.append(
            {
                "task": name,
                "classes": list(pre.task.class_names),
                "positive_class": pre.task.positive_name,
                "available": bool(
                    enabled and ONLINE_ADAPTERS_IMPLEMENTED and pre.available
                ),
                "fusion": fusion_info(name),
                "missing_artifacts": pre.missing,
            }
        )
    return {
        "inference_enabled": enabled,
        "model_available": bool(
            enabled
            and ONLINE_ADAPTERS_IMPLEMENTED
            and all(item["available"] for item in tasks)
        ),
        "tasks": tasks,
        "reason": health_info()["reason"],
    }


__all__ = [
    "Preflight",
    "fusion_info",
    "health_info",
    "inference_enabled",
    "models_info",
    "predict_text",
    "preflight",
]
