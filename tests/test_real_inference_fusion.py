"""Phase 9 verification tests — finalized fusion arithmetic (verbatim, no retraining).

These tests lock the production ``backend.inference.fusion.fuse`` implementation
against the finalized fusion registry (``backend.services.tasks.FUSION``) and the
finalized weights / thresholds from
``reports/fusion/generated/metrics/fusion_final_validation.json``. No model is
loaded and nothing is fitted, tuned or calibrated here.
"""

from __future__ import annotations

import math

import pytest

from backend.inference.fusion import fuse
from backend.services.tasks import FUSION, TASK_ORDER, task_spec


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(value)))


def test_task1_weighted_fusion_uses_finalized_weights() -> None:
    spec = FUSION["task1"]
    result = fuse(
        "task1",
        probability_by_family={"deterministic": 0.8, "gnn_v2": 0.4},
        spec=spec,
    )
    expected = 0.75 * 0.8 + 0.25 * 0.4
    assert result["probability"] == pytest.approx(expected)
    assert result["label"] == (1 if expected >= spec.threshold else 0)
    assert result["candidate"] == "deterministic+gnn_v2"
    assert result["rule"] == "weighted"
    assert result["weights"] == [0.75, 0.25]
    assert result["threshold"] == 0.5


def test_task2_weighted_fusion_blends_three_families() -> None:
    spec = FUSION["task2"]
    result = fuse(
        "task2",
        probability_by_family={"deterministic": 0.6, "gnn_v1": 0.5, "gnn_v2": 0.4},
        spec=spec,
    )
    expected = 0.5 * 0.6 + 0.25 * 0.5 + 0.25 * 0.4
    assert result["probability"] == pytest.approx(expected)
    assert result["families"] == ["deterministic", "gnn_v1", "gnn_v2"]
    assert result["threshold"] == 0.5


def test_task5_stack_fusion_applies_finalized_logistic_stack() -> None:
    spec = FUSION["task5"]
    det, gnn_v1 = 0.7, 0.6
    expected_z = spec.stack_coef[0] * det + spec.stack_coef[1] * gnn_v1 + spec.stack_intercept
    expected_p = _sigmoid(expected_z)
    result = fuse(
        "task5",
        probability_by_family={"deterministic": det, "gnn_v1": gnn_v1},
        spec=spec,
    )
    assert result["probability"] == pytest.approx(expected_p)
    assert result["label"] == (1 if expected_p >= spec.threshold else 0)
    assert result["candidate"] == "deterministic+gnn_v1"
    assert result["rule"] == "stack"
    assert result["stack_coef"] == list(spec.stack_coef)
    assert result["stack_intercept"] == spec.stack_intercept
    assert result["threshold"] == 0.85


def test_biscope_ai_only_weighted_fusion_uses_finalized_weights() -> None:
    spec = FUSION["biscope_ai_only"]
    result = fuse(
        "biscope_ai_only",
        probability_by_family={"deterministic": 0.5, "gnn_v1": 0.5, "gnn_v2": 0.5},
        spec=spec,
    )
    expected = 0.3 * 0.5 + 0.55 * 0.5 + 0.15 * 0.5
    assert result["probability"] == pytest.approx(expected)
    assert result["rule"] == "weighted"
    assert result["weights"] == [0.3, 0.55, 0.15]
    assert result["threshold"] == 0.5


def test_fusion_threshold_labels_positive_class_only() -> None:
    # Above-threshold -> positive class (label 1); below -> negative (label 0).
    above = fuse("task1", probability_by_family={"deterministic": 0.9, "gnn_v2": 0.1})
    assert above["label"] == 1
    below = fuse("task1", probability_by_family={"deterministic": 0.1, "gnn_v2": 0.0})
    assert below["label"] == 0


def test_task_specs_class_names_are_stable() -> None:
    assert task_spec("task1").positive_name == "llm_produced_paraphrase"
    assert task_spec("task2").positive_name == "ai_generated"
    assert task_spec("task5").positive_name == "deep_ai_paraphrase"
    assert task_spec("biscope_ai_only").positive_name == "ai_paraphrased"
    assert TASK_ORDER == ("task1", "task2", "task5", "biscope_ai_only")
