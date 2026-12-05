"""Label-free prediction files, metrics and JSON helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from graph_model.evaluation.metrics import compute_metrics
from graph_model.evaluation.threshold import read_prediction_file

from . import paths


def write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write_predictions(
    path: str | Path, sample_ids: Sequence[str], probabilities: Sequence[float]
) -> Path:
    """Persist only immutable IDs and probabilities; never labels or truths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample_id, probability in zip(sample_ids, probabilities):
            handle.write(json.dumps({
                "sample_id": str(sample_id),
                "probability": float(probability),
            }) + "\n")
    return path


def read_predictions(path: str | Path) -> dict[str, float]:
    ids, probabilities = read_prediction_file(path)
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate sample_id in {path}")
    return dict(zip(ids, probabilities))


def align_probabilities(
    sample_ids: Sequence[str], predictions: dict[str, float], source: str
) -> list[float]:
    missing = [str(sample_id) for sample_id in sample_ids if str(sample_id) not in predictions]
    if missing:
        raise ValueError(f"{source}: {len(missing)} missing predictions (first {missing[:3]})")
    return [float(predictions[str(sample_id)]) for sample_id in sample_ids]


def evaluate(
    sample_ids: Sequence[str],
    probabilities: Sequence[float],
    labels: dict[str, int],
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    truth = [int(labels[str(sample_id)]) for sample_id in sample_ids]
    return compute_metrics(truth, probabilities, threshold=threshold)


def prediction_path(model: str, track: str, split_tag: str, seed: int = 42) -> Path:
    return paths.PREDICTIONS / f"{model}_{track}_{split_tag}_s{seed}.jsonl"


def save_metrics(name: str, payload: Any) -> Path:
    return write_json(paths.METRICS / name, payload)
