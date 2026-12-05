"""Validation-only decision-threshold selection.

Thresholds are fitted on validation probabilities and reported as
validation-selected numbers. The fixed 0.5 operating point is always kept
alongside so the validation-selection optimism is visible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from graph_model.evaluation.metrics import compute_metrics


def _f1_macro(truth: np.ndarray, pred: np.ndarray) -> float:
    """Vectorized macro-F1; equivalent to sklearn's binary macro-F1."""
    scores = []
    for label in (0, 1):
        true_positive = int(np.sum((truth == label) & (pred == label)))
        false_positive = int(np.sum((truth != label) & (pred == label)))
        false_negative = int(np.sum((truth == label) & (pred != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float((scores[0] + scores[1]) / 2)


def sweep_threshold(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    steps: int = 99,
) -> dict[str, Any]:
    """Maximize validation macro-F1 over thresholds in (0, 1).

    The sweep itself uses a vectorized F1 calculation; full sklearn metrics are
    computed once at the selected threshold. This keeps the sweep cheap enough
    to rerun after every experiment grid.
    """
    truth = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_prob, dtype=float)
    thresholds = [(index + 1) / (steps + 1) for index in range(steps)]
    best_threshold = 0.5
    best_metric = -1.0
    curve: list[dict[str, float]] = []
    for threshold in thresholds:
        score = _f1_macro(truth, prob >= threshold)
        curve.append({"threshold": round(threshold, 4), "f1_macro": score})
        if score > best_metric:
            best_metric = score
            best_threshold = threshold
    return {
        "tuned_threshold": round(best_threshold, 4),
        "tuned_f1_macro": best_metric,
        "metrics_at_tuned_threshold": compute_metrics(
            y_true, y_prob, threshold=best_threshold
        ),
        "sweep_curve": curve,
    }


def read_prediction_file(path: str | Path) -> tuple[list[str], list[float]]:
    sample_ids: list[str] = []
    probabilities: list[float] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            import json

            record = json.loads(line)
            sample_ids.append(str(record["sample_id"]))
            probabilities.append(float(record["probability"]))
    return sample_ids, probabilities
