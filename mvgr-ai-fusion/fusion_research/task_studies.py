"""Task 1/2 consistency, Task 5 imbalance and BiScope diagnostics.

All experiments in this module use strict OOF folds carved out of the outer
train partition. No outer validation label is ever used for fitting.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from torch.utils.data import DataLoader, WeightedRandomSampler

from graph_model.evaluation.metrics import compute_metrics

from . import context, fusion, gnn, io, paths

TRACK5 = "task5"
BISCOPE = "biscope_ai_only"


def _fold_probabilities(
    ctx: context.FusionContext, track: str, model: str, view: str | None, seed: int
) -> tuple[list[list[str]], list[list[float]]]:
    ids_all: list[list[str]] = []
    probs_all: list[list[float]] = []
    family = "deterministic" if model == "deterministic" else f"{model}_{view}"
    # Deterministic refits are seed-independent: only canonical s42 files exist.
    prediction_seed = 42 if model == "deterministic" else seed
    for fold in ctx.inner[track]:
        ids = fold["validation_ids"]
        table = io.read_predictions(
            io.prediction_path(family, track, f"fold{fold['fold']}", prediction_seed)
        )
        ids_all.append(ids)
        probs_all.append(io.align_probabilities(ids, table, family))
    return ids_all, probs_all


def consistency(ctx: context.FusionContext, seeds: list[int]) -> dict[str, Any]:
    """Per-fold OOF consistency per seed for Task 1 and Task 2."""
    result: dict[str, Any] = {}
    for track in ("task1", "task2"):
        labels = ctx.cohorts[track].labels
        per_model: dict[str, Any] = {}
        for model in ("deterministic", "gnn_v1", "gnn_v2"):
            per_model[model] = {}
            for view in (("lexical", "syntactic") if model != "deterministic" else (None,)):
                per_seed: dict[str, Any] = {}
                for seed in seeds:
                    ids_all, probs_all = _fold_probabilities(ctx, track, model, view, seed)
                    folds = []
                    for ids, probabilities in zip(ids_all, probs_all):
                        folds.append(compute_metrics(
                            [int(labels[sample_id]) for sample_id in ids], probabilities
                        ))
                    scores = [float(item["f1_macro"]) for item in folds]
                    per_seed[str(seed)] = {
                        "folds": [
                            {
                                "fold": index,
                                "n": item["n_samples"],
                                "accuracy": item["accuracy"],
                                "f1_macro": item["f1_macro"],
                                "roc_auc": item["roc_auc"],
                            }
                            for index, item in enumerate(folds)
                        ],
                        "mean_f1_macro": float(np.mean(scores)),
                        "f1_macro_std": float(np.std(scores)),
                    }
                means = [payload["mean_f1_macro"] for payload in per_seed.values()]
                per_model[model][view or "combined"] = {
                    "per_seed": per_seed,
                    "seed_spread": {
                        "min": float(min(means)),
                        "max": float(max(means)),
                        "mean": float(np.mean(means)),
                        "std": float(np.std(means)),
                    },
                }
        result[track] = per_model
    io.save_metrics("task1_task2_consistency.json", result)
    return result


# --------------------------------------------------------------------------- #
# Task 5: imbalance interventions
# --------------------------------------------------------------------------- #
def _task5_train_variant(
    ctx: context.FusionContext,
    fold_index: int,
    *,
    pos_weight_multiplier: float,
    balanced_sampling: bool,
    seed: int,
) -> dict[str, Any]:
    """Retrain the finalized Task 5 v2 view with imbalance-aware settings."""
    from gnn_v2.data import bundle_path, load_bundle
    from gnn_v2.models import V2GraphClassifier
    from gnn_v2.trainer import (
        LabeledDataset, binary_loss, collate_labeled, make_loader, set_seed,
    )

    config = gnn._tag_config(ctx.config_v2, "oof", "v2")
    config["graph"]["bundle_root"] = str(paths.BUNDLES / "v2" / "oof")
    if not (paths.BUNDLES / "v2" / "oof" / "base" / TRACK5 / "lexical.pt").exists():
        gnn._prepare_v2(ctx, TRACK5, "oof")
    view = "lexical"
    finalist = ctx.v2_finalists[TRACK5][view]
    kwargs = gnn.v2_model_kwargs(finalist)
    bundle = load_bundle(bundle_path(config, TRACK5, view, finalist["graph_mod"]))

    fold = ctx.inner[TRACK5][fold_index]
    labels = ctx.cohorts[TRACK5].labels
    train_ids, val_ids = fold["train_ids"], fold["validation_ids"]
    dataset = LabeledDataset(bundle["graphs"], train_ids, labels)
    if balanced_sampling:
        targets = np.asarray([float(labels[sample_id]) for sample_id in train_ids])
        positives, negatives = float(targets.sum()), float(len(targets) - targets.sum())
        weights = np.where(targets == 1, 1.0 / max(positives, 1), 1.0 / max(negatives, 1))
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        train_loader = DataLoader(
            dataset, batch_size=32, sampler=sampler, collate_fn=collate_labeled
        )
    else:
        train_loader = make_loader(
            bundle["graphs"], train_ids, labels, batch_size=32, shuffle=True
        )
    val_loader = make_loader(
        bundle["graphs"], val_ids, labels, batch_size=32, shuffle=False
    )

    set_seed(seed)
    torch.set_num_threads(int(config["execution"].get("num_threads", 4)))
    model = V2GraphClassifier(bundle=bundle, config=config, **kwargs)
    train_cfg = dict(ctx.v2_train_kwargs)
    positives = int(sum(int(labels[sample_id]) == 1 for sample_id in train_ids))
    negatives = len(train_ids) - positives
    pos_weight = None
    if (not balanced_sampling) or pos_weight_multiplier != 1.0:
        pos_weight = torch.tensor(
            [negatives / max(positives, 1) * pos_weight_multiplier], dtype=torch.float32
        )
    criterion = lambda logits, targets: binary_loss(logits, targets, pos_weight, train_cfg)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    best_state: dict[str, Any] | None = None
    best_score = float("-inf")
    best_probabilities: list[float] = []
    best_epoch = 0
    for epoch in range(1, 11):
        model.train()
        for batch, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), targets)
            loss.backward()
            optimizer.step()
        model.eval()
        probabilities: list[float] = []
        truths: list[int] = []
        with torch.no_grad():
            for batch, targets in val_loader:
                probabilities.extend(torch.sigmoid(model(batch)).cpu().numpy().tolist())
                truths.extend(targets.numpy().tolist())
        score = float(compute_metrics(truths, probabilities)["f1_macro"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_probabilities = probabilities
    if best_state is None:
        raise RuntimeError("Task 5 variant trained no epoch")
    model.load_state_dict(best_state)
    model.eval()
    final_probabilities: list[float] = []
    with torch.no_grad():
        for batch, _ in val_loader:
            final_probabilities.extend(torch.sigmoid(model(batch)).cpu().numpy().tolist())
    return {
        "fold": fold_index,
        "sample_ids": val_ids,
        "probabilities": final_probabilities,
        "best_epoch": best_epoch,
        "pos_weight": float(pos_weight.item()) if pos_weight is not None else None,
        "balanced_sampling": bool(balanced_sampling),
    }


def _calibration_experiment(
    y: np.ndarray, probabilities: np.ndarray
) -> dict[str, Any]:
    """Cross-fitted Platt/isotonic calibration on OOF predictions only."""
    results: dict[str, Any] = {}
    predictions = np.zeros_like(probabilities)
    for fold in range(3):
        train_mask = np.arange(len(y)) % 3 != fold
        test_mask = ~train_mask
        logits = np.log(np.clip(probabilities[train_mask], 1e-6, 1 - 1e-6) / (
            1 - np.clip(probabilities[train_mask], 1e-6, 1 - 1e-6)
        ))
        platt = LogisticRegression(max_iter=1000).fit(logits.reshape(-1, 1), y[train_mask])
        test_logits = np.log(np.clip(probabilities[test_mask], 1e-6, 1 - 1e-6) / (
            1 - np.clip(probabilities[test_mask], 1e-6, 1 - 1e-6)
        ))
        predictions[test_mask] = platt.predict_proba(test_logits.reshape(-1, 1))[:, 1]
    results["platt"] = compute_metrics(y.tolist(), predictions.tolist())

    iso_predictions = np.zeros_like(probabilities)
    for fold in range(3):
        train_mask = np.arange(len(y)) % 3 != fold
        test_mask = ~train_mask
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            probabilities[train_mask], y[train_mask]
        )
        iso_predictions[test_mask] = iso.predict(probabilities[test_mask])
    results["isotonic"] = compute_metrics(y.tolist(), iso_predictions.tolist())
    return results


def task5(ctx: context.FusionContext, seeds: list[int]) -> dict[str, Any]:
    cohort = ctx.cohorts[TRACK5]
    labels = cohort.labels
    counts = cohort.class_counts()
    class_counts = {
        str(label): int(counts[cohort.spec.class_names[label]]) for label in (0, 1)
    }
    minority_label = min(class_counts, key=class_counts.get)
    majority_label = "1" if minority_label == "0" else "0"
    majority_baseline = max(class_counts.values()) / sum(class_counts.values())

    # BCE pos_weight = (n_negative / n_positive) * multiplier. Task 5's positive
    # label (1, deep_ai_paraphrase) is the 94.45% majority, so multipliers below
    # 1 shift the loss toward the minority human_original class.
    variants = {
        "balanced_pos_weight": (1.0, False),
        "minority_focus_2x": (0.5, False),
        "minority_focus_4x": (0.25, False),
        "balanced_sampling": (1.0, True),
        "minority_focus_2x_plus_sampling": (0.5, True),
        "majority_focus_2x": (2.0, False),
        "majority_focus_4x": (4.0, False),
    }
    experiment: dict[str, Any] = {
        "class_counts": class_counts,
        "class_names": {str(label): cohort.spec.class_names[label] for label in (0, 1)},
        "minority_label": minority_label,
        "majority_label": majority_label,
        "majority_baseline_accuracy": float(majority_baseline),
        "pos_weight_note": (
            "pos_weight = (n_negative / n_positive) * multiplier; label 1 is the "
            "majority, so multiplier < 1 upweights the minority class"
        ),
        "variants": {},
    }
    for name, (multiplier, sampler) in variants.items():
        runs = [
            _task5_train_variant(
                ctx, index, pos_weight_multiplier=multiplier,
                balanced_sampling=sampler, seed=seeds[0],
            )
            for index in range(3)
        ]
        ids = [sample_id for run in runs for sample_id in run["sample_ids"]]
        probabilities = np.asarray(
            [probability for run in runs for probability in run["probabilities"]], dtype=float
        )
        y = np.asarray([int(labels[sample_id]) for sample_id in ids], dtype=int)
        threshold, tuned_score = fusion.choose_threshold(
            y, probabilities, min_majority_recall=0.80, protected_label=majority_label
        )
        fixed = compute_metrics(y.tolist(), probabilities.tolist(), threshold=0.5)
        tuned = compute_metrics(y.tolist(), probabilities.tolist(), threshold=threshold)
        calibration = _calibration_experiment(y, probabilities)
        experiment["variants"][name] = {
            "setting": {
                "pos_weight_multiplier": multiplier,
                "balanced_sampling": sampler,
                "best_epochs": [run["best_epoch"] for run in runs],
                "effective_pos_weight": runs[0]["pos_weight"],
            },
            "fixed_0.5": fixed,
            "oof_tuned": {"threshold": threshold, "metrics": tuned, "oof_macro_f1": tuned_score},
            "minority_recall_at_tuned": tuned["per_class"][minority_label]["recall"],
            "majority_recall_at_tuned": tuned["per_class"][majority_label]["recall"],
            "cross_fitted_calibration": {
                key: {
                    "f1_macro": value["f1_macro"],
                    "minority_recall": value["per_class"][minority_label]["recall"],
                    "majority_recall": value["per_class"][majority_label]["recall"],
                }
                for key, value in calibration.items()
            },
            "minority_recall_at_0.5": fixed["per_class"][minority_label]["recall"],
            "majority_recall_at_0.5": fixed["per_class"][majority_label]["recall"],
        }
        print(f"[task5] {name}: macro-F1={fixed['f1_macro']:.4f} "
              f"minority(label {minority_label}) recall="
              f"{fixed['per_class'][minority_label]['recall']:.4f} "
              f"majority(label {majority_label}) recall="
              f"{fixed['per_class'][majority_label]['recall']:.4f}", flush=True)
    io.save_metrics("task5_imbalance.json", experiment)
    return experiment


# --------------------------------------------------------------------------- #
# BiScope diagnostics
# --------------------------------------------------------------------------- #
def biscope(ctx: context.FusionContext, seeds: list[int]) -> dict[str, Any]:
    labels = ctx.cohorts[BISCOPE].labels
    val_ids = ctx.outer[BISCOPE]["validation_ids"]
    y_val = np.asarray([int(labels[sample_id]) for sample_id in val_ids], dtype=int)

    graph_sizes: dict[str, Any] = {}
    for family, source in (
        ("v2", paths.V2_ROOT / "data" / "bundles" / "base"),
        ("v1", paths.REPO_ROOT / "data" / "derived" / "gnn" / "pt_strict_aug"),
    ):
        entry: dict[str, Any] = {}
        for view in ("lexical", "syntactic"):
            path = source / BISCOPE / f"{view}.pt"
            if not path.exists():
                continue
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
            graphs = payload.get("graphs", {})
            entry[view] = {
                "n_graphs": len(graphs),
                "mean_nodes": float(np.mean([graph.num_nodes for graph in graphs.values()])),
                "median_nodes": float(np.median([graph.num_nodes for graph in graphs.values()])),
                "mean_edges": float(np.mean([
                    graph.edge_index.size(1) for graph in graphs.values()
                ])),
                "vocabulary_size": int(payload.get("vocabulary_size", 0)),
            }
        graph_sizes[family] = entry

    outer = fusion.averaged_family_probabilities(BISCOPE, "outer", seeds)
    validation: dict[str, Any] = {}
    for family in fusion.FAMILIES:
        probabilities = np.asarray(
            io.align_probabilities(val_ids, outer[family], family), dtype=float
        )
        validation[family] = compute_metrics(y_val.tolist(), probabilities.tolist())
    fold_ids = [fold["validation_ids"] for fold in ctx.inner[BISCOPE]]
    for family in fusion.FAMILIES:
        fold_metrics = []
        for index, ids in enumerate(fold_ids):
            table = fusion.averaged_family_probabilities(
                BISCOPE, "oof", seeds, fold=index
            )[family]
            probs = io.align_probabilities(ids, table, family)
            fold_metrics.append(compute_metrics(
                [int(labels[sample_id]) for sample_id in ids], probs
            )["f1_macro"])
        validation[family]["oof_fold_f1_macro"] = [float(item) for item in fold_metrics]

    # Training duration and representation evidence from the finalized runs.
    v1_results = [
        item for item in json_load(paths.V1_STRICT_RESULTS)
        if item.get("track") == BISCOPE and item.get("metrics")
    ]
    v2_results = [
        item for item in json_load(paths.V2_RESULTS)
        if item.get("track") == BISCOPE and item.get("metrics")
    ]
    durations = {
        "v1_mean_seconds": float(np.mean([item["duration_seconds"] for item in v1_results])),
        "v2_mean_seconds": float(np.mean([item["training_seconds"] for item in v2_results])),
    }
    result = {
        "graph_sizes": graph_sizes,
        "validation_metrics": validation,
        "training_duration": durations,
        "finalist_evidence": {
            "v1_best": sorted(v1_results, key=lambda item: item["metrics"]["f1_macro"], reverse=True)[:3],
            "v2_best": sorted(v2_results, key=lambda item: item["metrics"]["f1_macro"], reverse=True)[:3],
        },
    }
    io.save_metrics("biscope_diagnostics.json", result)
    return result


def json_load(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)
