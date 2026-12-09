"""End-to-end real inference pipeline for MVGR-AI.

``RealInferencePipeline`` wires the three finalized branches into one honest
online predictor:

1. deterministic branch  -> strict-split deployment bundle -> raw text -> XGBoost
2. GNN v1 branch          -> frozen checkpoints                        -> raw text -> graph -> GNN -> sigmoid
3. GNN v2 branch          -> frozen checkpoints                        -> raw text -> graph -> GNN -> sigmoid

and applies the finalized fusion configuration for the selected task. The fusion
arithmetic is implemented verbatim and never recomputed; nothing is calibrated.

Models are loaded once per pipeline instance (at service startup).
"""

from __future__ import annotations

from typing import Any

from backend.inference import fusion as fusion_module
from backend.inference import gnn_v1 as gnn_v1_module
from backend.inference import gnn_v2 as gnn_v2_module
from backend.inference.deterministic import DeterministicAdapter, load_adapters
from backend.inference.evidence import summarize_evidence
from backend.inference.artifacts import SEEDS, VIEWS
from backend.inference.fusion import fuse
from backend.services.tasks import TASK_ORDER, fusion_spec, task_spec

FamilyProbs = dict[str, float]


class RealInferencePipeline:
    """Load the finalized branches once and predict from raw text."""

    def __init__(self) -> None:
        self.deterministic: dict[str, DeterministicAdapter] = load_adapters()
        self._v1: dict[str, dict[tuple[str, int], gnn_v1_module.GNNV1Adapter]] = {
            task: {} for task in TASK_ORDER
        }
        self._v2: dict[str, dict[tuple[str, int], gnn_v2_module.GNNV2Adapter]] = {
            task: {} for task in TASK_ORDER
        }

        for task in TASK_ORDER:
            spec = fusion_spec(task)
            if "gnn_v1" in spec.families:
                for view in VIEWS:
                    for seed in SEEDS:
                        adapter = gnn_v1_module.GNNV1Adapter(task, view, seed=seed)
                        self._v1[task][(view, seed)] = adapter
            if "gnn_v2" in spec.families:
                for view in VIEWS:
                    for seed in SEEDS:
                        adapter = gnn_v2_module.GNNV2Adapter(task, view, seed=seed)
                        self._v2[task][(view, seed)] = adapter

    # ------------------------------------------------------------------ #
    # family probabilities
    # ------------------------------------------------------------------ #
    def _family_deterministic(
        self, task: str, text: str
    ) -> tuple[float, dict[str, Any]]:
        adapter = self.deterministic[task]
        prediction, bundle = adapter.predict_with_evidence(text)
        return float(prediction.probability), bundle

    def _family_gnn_v1(self, task: str, text: str) -> float:
        adapters = self._v1[task]
        values: list[float] = []
        for view in VIEWS:
            for seed in SEEDS:
                adapter = adapters[(view, seed)]
                adapter.task = task
                adapter.view = view
                adapter.seed = seed
                adapter.sample_id = f"inference:{task}:{view}:s{seed}"
                values.append(float(adapter.probability(str(text))))
        return float(sum(values) / len(values))

    def _family_gnn_v2(self, task: str, text: str) -> float:
        adapters = self._v2[task]
        values: list[float] = []
        for view in VIEWS:
            for seed in SEEDS:
                adapter = adapters[(view, seed)]
                adapter.task = task
                adapter.view = view
                adapter.seed = seed
                adapter.sample_id = f"inference:{task}:{view}:s{seed}"
                values.append(float(adapter.probability(str(text))))
        return float(sum(values) / len(values))

    def _families_with_evidence(
        self, task: str, text: str
    ) -> tuple[FamilyProbs, dict[str, Any]]:
        task_spec(task)
        result: FamilyProbs = {}
        deterministic_probability, bundle = self._family_deterministic(task, text)
        result["deterministic"] = deterministic_probability
        spec = fusion_spec(task)
        if "gnn_v1" in spec.families:
            result["gnn_v1"] = self._family_gnn_v1(task, text)
        if "gnn_v2" in spec.families:
            result["gnn_v2"] = self._family_gnn_v2(task, text)
        return result, bundle

    def family_probabilities(self, task: str, text: str) -> FamilyProbs:
        families, _ = self._families_with_evidence(task, text)
        return families

    # ------------------------------------------------------------------ #
    # full prediction
    # ------------------------------------------------------------------ #
    def predict(self, task: str, text: str) -> dict[str, Any]:
        task_spec(task)
        families, bundle = self._families_with_evidence(task, text)
        spec = fusion_spec(task)
        fused = fuse(task, probability_by_family=families, spec=spec)
        # Evidence is derived from the very tables the deterministic branch just
        # consumed. A summary failure must never invalidate the prediction.
        evidence: dict[str, Any] | None
        evidence_reason: str | None
        try:
            evidence = summarize_evidence(text, bundle)
            evidence_reason = None
        except Exception as exc:  # noqa: BLE001 - preserve the successful prediction
            evidence = None
            evidence_reason = f"Evidence summary unavailable: {type(exc).__name__}: {exc}"
        return {
            "task": task,
            "label": int(fused["label"]),
            "positive_class": int(fused["positive_class"]),
            "probability": float(fused["probability"]),
            "threshold": float(fused["threshold"]),
            "candidate": str(fused["candidate"]),
            "rule": str(fused["rule"]),
            "families": {str(k): float(v) for k, v in families.items()},
            "fusion": {
                "candidate": fused["candidate"],
                "rule": fused["rule"],
                "weights": fused["weights"],
                "stack_coef": fused["stack_coef"],
                "stack_intercept": fused["stack_intercept"],
                "threshold": fused["threshold"],
            },
            "class_names": list(task_spec(task).class_names),
            "positive_name": task_spec(task).positive_name,
            "negative_name": task_spec(task).negative_name,
            "evidence": evidence,
            "evidence_reason": evidence_reason,
        }

    # ------------------------------------------------------------------ #
    # availability
    # ------------------------------------------------------------------ #
    def is_ready(self) -> bool:
        return True


__all__ = [
    "RealInferencePipeline",
]
