"""Finalized fusion arithmetic (implemented verbatim, never recomputed).

The weights, coefficients, intercepts, thresholds and family combinations below
are copied from the finalized artifacts
(``reports/fusion/generated/metrics/fusion_selection_oof.json`` and
``fusion_final_validation.json``). They are read-only: this module never fits, tunes
or recalibrates anything.
"""

from __future__ import annotations

import math
from typing import Any

from backend.services.tasks import FusionSpec, task_spec, fusion_spec

DEFAULT_THRESHOLD = 0.5


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(value)))


def fuse(
    task: str,
    *,
    probability_by_family: dict[str, float],
    spec: FusionSpec | None = None,
) -> dict[str, Any]:
    """Fuse family positive-class probabilities into one positive-class result.

    Weighted rules blend probabilities:

        p_fused = sum_i(weight_i * p_family_i)

    Stack rules apply a logistic stack to the raw family probabilities and then
    apply the finalized threshold:

        z       = sum_i(coef_i * p_family_i) + intercept
        p_fused = sigmoid(z)
        label  = 1 if p_fused >= threshold else 0
    """
    task_spec(task)
    spec = spec or fusion_spec(task)

    probabilities: dict[str, float] = {}
    for family in spec.families:
        value = float(probability_by_family.get(family, 0.0))
        probabilities[family] = value

    if spec.rule == "weighted":
        blended = 0.0
        for weight, family in zip(spec.weights, spec.families, strict=False):
            blended += float(weight) * float(probabilities[family])
        fused_probability = blended
        fused_threshold = float(spec.threshold)
    elif spec.rule == "stack":
        z = float(sum(
            float(coef) * float(probabilities[family])
            for coef, family in zip(spec.stack_coef, spec.families, strict=False)
        ))
        z += float(spec.stack_intercept or 0.0)
        fused_probability = sigmoid(z)
        fused_threshold = float(spec.threshold)
    elif spec.rule == "direct":
        fused_probability = float(probabilities[spec.families[0]])
        fused_threshold = DEFAULT_THRESHOLD
    else:
        raise ValueError(f"unknown fusion rule {spec.rule!r} for task {task!r}")

    label = 1 if fused_probability >= fused_threshold else 0
    return {
        "task": task,
        "candidate": spec.candidate,
        "rule": spec.rule,
        "families": list(spec.families),
        "weights": [float(w) for w in spec.weights],
        "stack_coef": [float(c) for c in spec.stack_coef],
        "stack_intercept": float(spec.stack_intercept) if spec.stack_intercept is not None else None,
        "threshold": float(spec.threshold),
        "probability": float(fused_probability),
        "label": int(label),
        "positive_class": 1,
    }


__all__ = ["DEFAULT_THRESHOLD", "fuse", "sigmoid"]
