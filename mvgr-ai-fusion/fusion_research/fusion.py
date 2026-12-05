"""Fusion fitted on OOF probabilities only; outer validation is evaluation-only."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from graph_model.evaluation.metrics import compute_metrics

from . import context, io, paths

FAMILIES = ("deterministic", "gnn_v1", "gnn_v2")
COMBINATIONS: dict[str, tuple[str, ...]] = {
    "deterministic": ("deterministic",),
    "gnn_v1": ("gnn_v1",),
    "gnn_v2": ("gnn_v2",),
    "deterministic+gnn_v1": ("deterministic", "gnn_v1"),
    "deterministic+gnn_v2": ("deterministic", "gnn_v2"),
    "deterministic+gnn_v1+gnn_v2": FAMILIES,
}


def _family_prediction_files(track: str, split_tag: str, seeds: list[int]) -> dict[str, list[Any]]:
    files: dict[str, list[Any]] = {"deterministic": [], "gnn_v1": [], "gnn_v2": []}
    # Deterministic refits are seed-independent; their canonical files use s42.
    files["deterministic"].append(io.prediction_path("deterministic", track, split_tag, 42))
    for seed in seeds:
        for view in ("lexical", "syntactic"):
            files["gnn_v1"].append(io.prediction_path(f"gnn_v1_{view}", track, split_tag, seed))
            files["gnn_v2"].append(io.prediction_path(f"gnn_v2_{view}", track, split_tag, seed))
    for family, paths_list in files.items():
        for path in paths_list:
            if not Path(path).exists():
                raise FileNotFoundError(f"missing prediction file: {path}")
    return files



def averaged_family_probabilities(
    track: str, split_tag: str, seeds: list[int], fold: int | None = None
) -> dict[str, dict[str, float]]:
    """Average view/seed predictions into one probability per family and sample."""
    tag = f"fold{fold}" if fold is not None else split_tag
    files = _family_prediction_files(track, tag, seeds)
    result: dict[str, dict[str, float]] = {}
    for family, paths_list in files.items():
        accum: dict[str, list[float]] = {}
        for path in paths_list:
            for sample_id, probability in io.read_predictions(path).items():
                accum.setdefault(sample_id, []).append(float(probability))
        result[family] = {
            sample_id: float(np.mean(values)) for sample_id, values in accum.items()
        }
    return result


def _aligned_matrix(
    sample_ids: list[str], families: tuple[str, ...], tables: dict[str, dict[str, float]]
) -> np.ndarray:
    return np.column_stack([
        io.align_probabilities(sample_ids, tables[family], family) for family in families
    ])


def _score(y: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    return compute_metrics(y.tolist(), probabilities.tolist(), threshold=threshold)


def fit_weighted_average(
    y: np.ndarray, matrix: np.ndarray, *, step: float = 0.05
) -> tuple[np.ndarray, float]:
    """Grid-search simplex weights by OOF macro-F1 (no labels outside OOF)."""
    increments = int(round(1.0 / step))
    best_weights = np.full(matrix.shape[1], 1.0 / matrix.shape[1])
    best_score = float("-inf")
    for combination in product(range(increments + 1), repeat=matrix.shape[1]):
        if sum(combination) != increments:
            continue
        weights = np.asarray(combination, dtype=float) / increments
        blended = matrix @ weights
        score = float(_score(y, blended)["f1_macro"])
        if score > best_score:
            best_score, best_weights = score, weights
    return best_weights, best_score


def fit_logistic_stack(y: np.ndarray, matrix: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(max_iter=2000, solver="lbfgs")
    model.fit(matrix, y)
    return model


def choose_threshold(
    y: np.ndarray, probabilities: np.ndarray, *, min_majority_recall: float = 0.0,
    protected_label: str = "0",
) -> tuple[float, float]:
    """Pick the OOF macro-F1 threshold, optionally protecting a class's recall.

    ``protected_label`` is the label whose recall must stay above
    ``min_majority_recall``; callers must pass the actual majority label because
    it is not always ``0`` (Task 5's majority is label ``1``).
    """
    best_threshold, best_score = 0.5, float("-inf")
    for threshold in np.linspace(0.05, 0.95, 91):
        metrics = _score(y, probabilities, float(threshold))
        if metrics["per_class"][protected_label]["recall"] < min_majority_recall:
            continue
        score = float(metrics["f1_macro"])
        if score > best_score:
            best_threshold, best_score = float(threshold), score
    return round(best_threshold, 3), best_score


def find_best_candidate(
    ctx: context.FusionContext, seeds: list[int]
) -> dict[str, Any]:
    """Select the best standalone/fused rule per track using OOF only."""
    selection: dict[str, Any] = {}
    for track in context.TRACK_ORDER:
        labels = ctx.cohorts[track].labels
        fold_ids: list[list[str]] = []
        for fold in ctx.inner[track]:
            fold_ids.append(fold["validation_ids"])
        tables = [
            averaged_family_probabilities(track, "oof", seeds, fold=index)
            for index in range(len(fold_ids))
        ]
        y_all = np.asarray(
            [int(labels[sample_id]) for ids in fold_ids for sample_id in ids], dtype=int
        )
        matrix_all = np.vstack([
            _aligned_matrix(ids, FAMILIES, table)
            for ids, table in zip(fold_ids, tables)
        ])
        probs_all = np.concatenate([
            io.align_probabilities(ids, table["deterministic"], "deterministic")
            for ids, table in zip(fold_ids, tables)
        ])

        evaluated: list[dict[str, Any]] = []
        for name, families in COMBINATIONS.items():
            indices = [FAMILIES.index(family) for family in families]
            train_matrix = matrix_all[:, indices]
            direct = matrix_all[:, indices[0]] if len(indices) == 1 else None
            if len(indices) == 1:
                candidate_probs = {"direct": direct}
            else:
                weights, _ = fit_weighted_average(y_all, train_matrix)
                stack = fit_logistic_stack(y_all, train_matrix)
                candidate_probs = {
                    "weighted": train_matrix @ weights,
                    "stack": stack.predict_proba(train_matrix)[:, 1],
                    "weights": weights,
                }
            for rule, probabilities in candidate_probs.items():
                if rule in {"weights"}:
                    continue
                if rule == "direct":
                    threshold, score_value = 0.5, float(_score(y_all, probabilities)["f1_macro"])
                else:
                    threshold, score_value = choose_threshold(y_all, probabilities)
                evaluated.append({
                    "candidate": name,
                    "rule": rule,
                    "oof_threshold": round(float(threshold), 3),
                    "oof_f1_macro": float(score_value),
                })
        evaluated.sort(key=lambda item: item["oof_f1_macro"], reverse=True)
        best = evaluated[0]
        selection[track] = {
            "ranked": evaluated,
            "selected": best,
            "majority_baseline_accuracy": float(max(np.mean(y_all == 0), np.mean(y_all == 1))),
            "deterministic_oof_majority_recall": float(
                _score(y_all, probs_all)["per_class"]["0"]["recall"]
            ),
        }
    io.save_metrics("fusion_selection_oof.json", selection)
    return selection


def evaluate_final(
    ctx: context.FusionContext, seeds: list[int], selection: dict[str, Any]
) -> dict[str, Any]:
    """Apply OOF-selected candidates to the untouched outer validation rows."""
    final: dict[str, Any] = {}
    for track in context.TRACK_ORDER:
        labels = ctx.cohorts[track].labels
        val_ids = ctx.outer[track]["validation_ids"]
        y_val = np.asarray([int(labels[sample_id]) for sample_id in val_ids], dtype=int)
        outer = averaged_family_probabilities(track, "outer", seeds)
        matrix_val = _aligned_matrix(val_ids, FAMILIES, outer)

        fold_ids = [fold["validation_ids"] for fold in ctx.inner[track]]
        tables = [
            averaged_family_probabilities(track, "oof", seeds, fold=index)
            for index in range(len(fold_ids))
        ]
        y_oof = np.asarray(
            [int(labels[sample_id]) for ids in fold_ids for sample_id in ids], dtype=int
        )
        matrix_oof = np.vstack([
            _aligned_matrix(ids, FAMILIES, table) for ids, table in zip(fold_ids, tables)
        ])

        rows: list[dict[str, Any]] = []
        for name, families in COMBINATIONS.items():
            indices = [FAMILIES.index(family) for family in families]
            y_fit, x_fit, x_apply = y_oof, matrix_oof[:, indices], matrix_val[:, indices]
            if len(indices) == 1:
                fitted: dict[str, Any] = {"direct": None}
                val_probabilities: dict[str, Any] = {"direct": x_apply[:, 0]}
                oof_probabilities: dict[str, Any] = {"direct": x_fit[:, 0]}
            else:
                weights, _ = fit_weighted_average(y_fit, x_fit)
                stack = fit_logistic_stack(y_fit, x_fit)
                fitted = {"weights": weights.tolist(), "stack_coef": stack.coef_.tolist(),
                          "stack_intercept": float(stack.intercept_[0])}
                val_probabilities = {
                    "weighted": x_apply @ weights,
                    "stack": stack.predict_proba(x_apply)[:, 1],
                }
                oof_probabilities = {
                    "weighted": x_fit @ weights,
                    "stack": stack.predict_proba(x_fit)[:, 1],
                }
            for rule, val_prob in val_probabilities.items():
                if rule == "direct":
                    threshold = 0.5
                    threshold_source = "fixed_0.5"
                else:
                    threshold, _ = choose_threshold(y_fit, oof_probabilities[rule])
                    threshold_source = "fitted_on_oof_only"
                metrics = _score(y_val, val_prob, threshold)
                rows.append({
                    "candidate": name,
                    "rule": rule,
                    "threshold": threshold,
                    "threshold_source": threshold_source,
                    "fit_families": list(families),
                    "fit": {k: v for k, v in fitted.items() if k in (
                        "weights", "stack_coef", "stack_intercept"
                    )},
                    "validation_metrics": metrics,
                    "oof_metrics": _score(y_fit, oof_probabilities[rule], threshold),
                    "validation_probabilities": io.write_predictions(
                        paths.PREDICTIONS / f"fusion_{track}_{name}_{rule}_outer.jsonl",
                        val_ids, val_prob.tolist(),
                    ).as_posix(),
                })
        rows.sort(key=lambda item: item["validation_metrics"]["f1_macro"], reverse=True)
        final[track] = {
            "n_validation": len(val_ids),
            "majority_baseline_accuracy": float(max(np.mean(y_val == 0), np.mean(y_val == 1))),
            "rows": rows,
            "selected_by_oof": selection[track]["selected"],
        }
    io.save_metrics("fusion_final_validation.json", final)
    return final


def seed_consistency(
    ctx: context.FusionContext, seeds: list[int], selection: dict[str, Any]
) -> dict[str, Any]:
    """Re-evaluate the OOF-selected candidate independently for every seed."""
    result: dict[str, Any] = {}
    for seed in seeds:
        per_track: dict[str, Any] = {}
        for track in context.TRACK_ORDER:
            labels = ctx.cohorts[track].labels
            chosen = selection[track]["selected"]
            families = COMBINATIONS[chosen["candidate"]]
            indices = [FAMILIES.index(family) for family in families]

            fold_ids = [fold["validation_ids"] for fold in ctx.inner[track]]
            oof_tables = [
                averaged_family_probabilities(track, "oof", [seed], fold=index)
                for index in range(len(fold_ids))
            ]
            y_fit = np.asarray([
                int(labels[sample_id]) for ids in fold_ids for sample_id in ids
            ], dtype=int)
            x_fit = np.vstack([
                _aligned_matrix(ids, FAMILIES, table)
                for ids, table in zip(fold_ids, oof_tables)
            ])

            val_ids = ctx.outer[track]["validation_ids"]
            y_val = np.asarray([int(labels[sample_id]) for sample_id in val_ids], dtype=int)
            outer = averaged_family_probabilities(track, "outer", [seed])
            x_val = _aligned_matrix(val_ids, FAMILIES, outer)

            if len(indices) == 1:
                fit_prob, val_prob, threshold = x_fit[:, indices[0]], x_val[:, indices[0]], 0.5
            else:
                weights, _ = fit_weighted_average(y_fit, x_fit[:, indices])
                stack = fit_logistic_stack(y_fit, x_fit[:, indices])
                key = chosen["rule"]
                if key == "weighted":
                    fit_prob, val_prob = x_fit[:, indices] @ weights, x_val[:, indices] @ weights
                else:
                    fit_prob = stack.predict_proba(x_fit[:, indices])[:, 1]
                    val_prob = stack.predict_proba(x_val[:, indices])[:, 1]
                threshold, _ = choose_threshold(y_fit, fit_prob)
            fold_spread: list[float] = []
            offset = 0
            for fold in ctx.inner[track]:
                count = len(fold["validation_ids"])
                fold_spread.append(float(_score(
                    y_fit[offset:offset + count], fit_prob[offset:offset + count], threshold
                )["f1_macro"]))
                offset += count
            per_track[track] = {
                "candidate": chosen["candidate"],
                "rule": chosen["rule"],
                "threshold": float(threshold),
                "oof_fold_f1_macro": fold_spread,
                "validation_metrics": _score(y_val, val_prob, threshold),
            }
        result[str(seed)] = per_track
    io.save_metrics("fusion_seed_consistency.json", result)
    return result
