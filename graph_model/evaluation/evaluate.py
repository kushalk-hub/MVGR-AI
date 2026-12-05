"""Evaluation entry points and per-task report writers (validation only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from graph_model.evaluation.metrics import compute_metrics
from graph_model.evaluation.visualization import plot_confusion_matrix


@torch.no_grad()
def predict_probabilities(
    model: Any,
    loader: Any,
    *,
    device: torch.device,
) -> tuple[list[str], list[float]]:
    model.eval()
    sample_ids: list[str] = []
    probabilities: list[float] = []
    for batch, _labels in loader:
        batch = batch.to(device)
        logits = model(batch)
        probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        sample_ids.extend(batch.sample_id)
    return sample_ids, probabilities


@torch.no_grad()
def evaluate_loader(
    model: Any,
    loader: Any,
    *,
    device: torch.device,
    threshold: float,
) -> tuple[dict[str, Any], list[str], list[float], list[int]]:
    model.eval()
    probabilities: list[float] = []
    truths: list[int] = []
    sample_ids: list[str] = []
    for batch, labels in loader:
        batch = batch.to(device)
        logits = model(batch)
        probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        truths.extend(labels.numpy().tolist())
        sample_ids.extend(batch.sample_id)
    metrics = compute_metrics(truths, probabilities, threshold=threshold)
    return metrics, sample_ids, probabilities, truths


def write_prediction_file(
    path: str | Path,
    *,
    sample_ids: list[str],
    probabilities: list[float],
) -> Path:
    """Predictions contain only immutable IDs and probabilities (no labels)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample_id, probability in zip(sample_ids, probabilities):
            handle.write(json.dumps({"sample_id": sample_id, "probability": float(probability)}) + "\n")
    return path


def write_confusion_figure(
    config: dict[str, Any],
    *,
    run_id: str,
    class_names: list[str],
    matrix: list[list[int]],
) -> Path:
    path = Path(config["output"]["figures"]) / f"{run_id}_confusion.png"
    return plot_confusion_matrix(matrix, class_names, path, f"{run_id} (validation)")


def markdown_metric_table(rows: list[dict[str, Any]]) -> str:
    columns = [
        "run_id", "track", "view", "architecture", "n_train", "n_val",
        "f1_macro", "f1_weighted", "balanced_accuracy", "roc_auc", "pr_auc", "accuracy",
    ]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        rendered = []
        for column in columns:
            value = row.get(column)
            if isinstance(value, float):
                rendered.append(f"{value:.4f}" if np.isfinite(value) else "undefined")
            elif value is None:
                rendered.append("undefined")
            else:
                rendered.append(str(value))
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)
