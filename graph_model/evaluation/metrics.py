"""Binary classification metrics with explicit handling of undefined cases."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    truth = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    labels = [0, 1]
    classes_present = set(truth.tolist())

    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=labels, zero_division=0
    )
    per_class = {
        str(label): {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    }

    if len(classes_present) == 2:
        roc_auc: float | None = float(roc_auc_score(truth, prob))
        pr_auc: float | None = float(average_precision_score(truth, prob))
    else:
        roc_auc = None  # undefined when a class is absent
        pr_auc = None

    matrix = confusion_matrix(truth, pred, labels=labels)
    return {
        "n_samples": int(len(truth)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(truth, pred)),
        "precision": float(precision_score(truth, pred, zero_division=0)),
        "recall": float(recall_score(truth, pred, zero_division=0)),
        "f1_macro": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(truth, pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": matrix.astype(int).tolist(),  # rows=true, cols=pred
        "per_class": per_class,
        "classes_present": sorted(classes_present),
    }
