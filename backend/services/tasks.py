"""Authoritative task and fusion registry for online prediction.

The names, class mappings, fusion candidates, weights and thresholds below are
copied from the finalized fusion artifacts. They are read-only metadata: this
module never fits, tunes or alters a model.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    name: str
    class_names: tuple[str, str]
    positive_class: int = 1

    @property
    def positive_name(self) -> str:
        return self.class_names[self.positive_class]

    @property
    def negative_name(self) -> str:
        return self.class_names[1 - self.positive_class]


@dataclass(frozen=True)
class FusionSpec:
    candidate: str
    rule: str
    families: tuple[str, ...]
    threshold: float
    weights: tuple[float, ...] = ()
    stack_coef: tuple[float, ...] = ()
    stack_intercept: float | None = None


TASKS: dict[str, TaskSpec] = {
    "task1": TaskSpec(
        name="task1",
        class_names=("human_produced_paraphrase", "llm_produced_paraphrase"),
    ),
    "task2": TaskSpec(
        name="task2",
        class_names=("human_original", "ai_generated"),
    ),
    "task5": TaskSpec(
        name="task5",
        class_names=("human_original", "deep_ai_paraphrase"),
    ),
    "biscope_ai_only": TaskSpec(
        name="biscope_ai_only",
        class_names=("ai_original", "ai_paraphrased"),
    ),
}

TASK_ORDER: tuple[str, ...] = ("task1", "task2", "task5", "biscope_ai_only")

# Finalized selections from reports/fusion/generated/metrics/fusion_selection_oof.json
# and fusion_final_validation.json.
FUSION: dict[str, FusionSpec] = {
    "task1": FusionSpec(
        candidate="deterministic+gnn_v2",
        rule="weighted",
        families=("deterministic", "gnn_v2"),
        weights=(0.75, 0.25),
        threshold=0.5,
    ),
    "task2": FusionSpec(
        candidate="deterministic+gnn_v1+gnn_v2",
        rule="weighted",
        families=("deterministic", "gnn_v1", "gnn_v2"),
        weights=(0.5, 0.25, 0.25),
        threshold=0.5,
    ),
    "task5": FusionSpec(
        candidate="deterministic+gnn_v1",
        rule="stack",
        families=("deterministic", "gnn_v1"),
        weights=(0.65, 0.35),
        stack_coef=(7.36564189298425, 2.62483983419649),
        stack_intercept=-4.75778679821465,
        threshold=0.85,
    ),
    "biscope_ai_only": FusionSpec(
        candidate="deterministic+gnn_v1+gnn_v2",
        rule="weighted",
        families=("deterministic", "gnn_v1", "gnn_v2"),
        weights=(0.3, 0.55, 0.15),
        threshold=0.5,
    ),
}


def task_spec(task: str) -> TaskSpec:
    try:
        return TASKS[task]
    except KeyError as exc:
        raise ValueError(
            f"Unknown task {task!r}; expected one of {', '.join(TASK_ORDER)}"
        ) from exc


def fusion_spec(task: str) -> FusionSpec:
    task_spec(task)
    return FUSION[task]


__all__ = [
    "FUSION",
    "TASK_ORDER",
    "TASKS",
    "FusionSpec",
    "TaskSpec",
    "fusion_spec",
    "task_spec",
]
