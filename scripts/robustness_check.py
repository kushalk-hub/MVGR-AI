#!/usr/bin/env python
"""Multi-seed, group k-fold and nested-threshold checks on strict-split finalists.

Uses the leakage-safe strict split and the already-prepared strict augmented
bundles. One finalist per track is selected from the best augedge full-grid
run by fixed-0.5 validation macro-F1.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graph_model.datasets.graph_loader import make_loader  # noqa: E402
from graph_model.evaluation.metrics import compute_metrics  # noqa: E402
from graph_model.evaluation.threshold import sweep_threshold  # noqa: E402
from graph_model.graph_construction import persistence  # noqa: E402
from graph_model.tracks import (  # noqa: E402
    TRACK_ORDER,
    build_all_cohorts,
    group_disjoint_split,
    k_fold_group_splits,
    load_config,
    load_dataset,
)
from graph_model.training.trainer import set_seed, train_model  # noqa: E402

RESULTS = Path("reports/gnn/generated/results.json")
OUT_JSON = Path("reports/gnn/generated/robustness_results.json")
OUT_MD = Path("reports/gnn/06_robustness_check.md")
SEEDS = (42, 43, 44)
N_FOLDS = 3
RUN_ID = re.compile(
    r"^full_augedge_(task1|task2|task5|biscope_ai_only)_"
    r"(lexical|syntactic)_(gcn|sage|gat)_s42$"
)


def configure_strict(config: dict[str, Any]) -> None:
    config["split"]["link_source_rows"] = True
    config["split"]["link_near_duplicates"] = True
    base_root = Path(config["output"]["root"])
    strict_root = base_root / "strict"
    config["output"]["root"] = str(strict_root)
    for key in ("checkpoints", "predictions", "logs", "figures", "metrics", "manifests"):
        config["output"][key] = str(strict_root / Path(config["output"][key]).name)
        Path(config["output"][key]).mkdir(parents=True, exist_ok=True)
    Path(config["output"]["root"]).mkdir(parents=True, exist_ok=True)
    pt_root = Path(config["graph"]["pt_root"]).parent
    config["graph"]["pt_root"] = str(pt_root / (Path(config["graph"]["pt_root"]).name + "_strict"))
    config["model"]["feature_mode"] = "aug"


def select_finalists() -> dict[str, dict[str, str]]:
    best: dict[str, dict[str, Any]] = {}
    for result in json.loads(RESULTS.read_text(encoding="utf-8")):
        match = RUN_ID.match(result["run_id"])
        if not match:
            continue
        track, view, architecture = match.groups()
        score = float(result["metrics"]["f1_macro"])
        if track not in best or score > best[track]["score"]:
            best[track] = {"score": score, "view": view, "architecture": architecture}
    return {
        track: {"view": item["view"], "architecture": item["architecture"]}
        for track, item in best.items()
    }


def train_one(
    config: dict[str, Any],
    *,
    cohort: Any,
    split: dict[str, Any],
    bundle: dict[str, Any],
    run_id: str,
    architecture: str,
    track: str,
    view: str,
    seed: int,
) -> dict[str, Any]:
    labels = cohort.labels
    batch_size = int(config["training"]["batch_size"])
    train_loader = make_loader(
        bundle, list(split["train_ids"]), labels, batch_size=batch_size,
        shuffle=True, num_workers=0,
    )
    val_loader = make_loader(
        bundle, list(split["validation_ids"]), labels, batch_size=batch_size,
        shuffle=False, num_workers=0,
    )
    result = train_model(
        config=config,
        model_kwargs={
            "track": track,
            "view": view,
            "architecture": architecture,
            "feature_mode": "aug",
            "vocabulary_size": int(bundle["vocabulary_size"]),
            "vocabulary_sha256": bundle["vocabulary_sha256"],
            "graph_build_id": bundle["graph_build_id"],
            "numeric_feature_count": len(bundle["numeric_features"]),
            "pos_vocab_size": int(bundle.get("pos_vocab_size", 1)),
            "rel_vocab_size": int(bundle.get("rel_vocab_size", 1)),
        },
        train_loader=train_loader,
        val_loader=val_loader,
        run_id=run_id,
        class_names=list(cohort.spec.class_names),
        train_class_counts=split["train_class_counts"],
        seed=seed,
    )
    return {
        "run_id": run_id,
        "sample_ids": result["best_sample_ids"],
        "probabilities": result["best_probabilities"],
        "truth": result["best_truths"],
        "metrics": result["metrics"],
    }


def main() -> None:
    config = load_config("configs/gnn_config.yaml")
    configure_strict(config)
    config["model"]["use_edge_attr"] = True
    config["model"]["pooling"] = "mean"
    config["model"]["embedding_source"] = "learned"

    frame = load_dataset(config)
    cohorts = build_all_cohorts(config, frame)
    finalists = select_finalists()
    set_seed(int(config["split"]["seed"]))
    rows: list[dict[str, Any]] = []

    for track in TRACK_ORDER:
        if track not in finalists:
            continue
        choice = finalists[track]
        view, architecture = choice["view"], choice["architecture"]
        cohort = cohorts[track]
        bundle = persistence.load_graph_bundle(
            persistence.artifact_path(config, track, view, feature_mode="aug")
        )
        print(f"[robust] {track}: {view}/{architecture}")

        # --- multi-seed on the strict 80/20 split ---
        split = group_disjoint_split(cohort, config)
        seed_runs = []
        for seed in SEEDS:
            run_id = f"robust_multi_{track}_{view}_{architecture}_s{seed}"
            seed_runs.append(train_one(
                config, cohort=cohort, split=split, bundle=bundle,
                run_id=run_id, architecture=architecture, track=track, view=view, seed=seed,
            ))
        pooled: dict[str, list[float]] = {}
        for run in seed_runs:
            for sample_id, probability in zip(run["sample_ids"], run["probabilities"]):
                pooled.setdefault(sample_id, []).append(probability)
        sample_ids = sorted(pooled)
        averaged = [float(np.mean(pooled[sid])) for sid in pooled]
        truth = [cohort.labels[sid] for sid in sample_ids]
        seed_f1 = [run["metrics"]["f1_macro"] for run in seed_runs]
        rows.append({
            "track": track,
            "check": "multi_seed",
            "view": view,
            "architecture": architecture,
            "n_runs": len(seed_runs),
            "mean_seed_f1": float(np.mean(seed_f1)),
            "std_seed_f1": float(np.std(seed_f1)),
            "fixed": compute_metrics(truth, averaged, threshold=0.5),
            "tuned": sweep_threshold(truth, averaged),
        })

        # --- group k-fold with nested threshold selection ---
        folds = k_fold_group_splits(cohort, config, n_splits=N_FOLDS)
        fold_runs = [
            train_one(
                config, cohort=cohort, split=fold, bundle=bundle,
                run_id=f"robust_kfold{fold['fold']}_{track}_{view}_{architecture}_s42",
                architecture=architecture, track=track, view=view, seed=42,
            )
            for fold in folds
        ]
        oof: dict[str, tuple[float, int]] = {}
        for run in fold_runs:
            for sample_id, probability, label in zip(run["sample_ids"], run["probabilities"], run["truth"]):
                oof[sample_id] = (float(probability), int(label))
        oof_ids = sorted(oof)
        oof_prob = [oof[sid][0] for sid in oof_ids]
        oof_truth = [oof[sid][1] for sid in oof_ids]
        fold_f1 = [run["metrics"]["f1_macro"] for run in fold_runs]
        nested_scores: list[float] = []
        in_fold_scores: list[float] = []
        for run in fold_runs:
            held_out = set(run["sample_ids"])
            calibration_ids = [sid for sid in oof_ids if sid not in held_out]
            calibration_prob = [oof[sid][0] for sid in calibration_ids]
            calibration_truth = [oof[sid][1] for sid in calibration_ids]
            threshold = sweep_threshold(calibration_truth, calibration_prob)["tuned_threshold"]
            nested_scores.append(compute_metrics(run["truth"], run["probabilities"], threshold=threshold)["f1_macro"])
            in_fold_scores.append(sweep_threshold(run["truth"], run["probabilities"])["tuned_f1_macro"])
        rows.append({
            "track": track,
            "check": "group_k_fold",
            "view": view,
            "architecture": architecture,
            "n_runs": len(fold_runs),
            "mean_fold_f1": float(np.mean(fold_f1)),
            "std_fold_f1": float(np.std(fold_f1)),
            "fixed": compute_metrics(oof_truth, oof_prob, threshold=0.5),
            "tuned": sweep_threshold(oof_truth, oof_prob),
            "nested_threshold_f1": float(np.mean(nested_scores)),
            "in_fold_tuned_f1": float(np.mean(in_fold_scores)),
        })

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# Robustness checks (strict split, leakage-free)",
        "",
        "| Track | Check | Runs | Mean run macro-F1 | Pooled fixed-0.5 | Pooled tuned | Nested threshold |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        mean_key = "mean_seed_f1" if row["check"] == "multi_seed" else "mean_fold_f1"
        nested = (
            f"{row['nested_threshold_f1']:.4f}" if "nested_threshold_f1" in row else "n/a"
        )
        lines.append(
            f"| {row['track']} | {row['check']} | {row['n_runs']} | {row[mean_key]:.4f} | "
            f"{row['fixed']['f1_macro']:.4f} | {row['tuned']['tuned_f1_macro']:.4f} | {nested} |"
        )
    lines += [
        "",
        "`nested_threshold_f1` selects the threshold on the other folds' out-of-fold "
        "probabilities and evaluates it on the held-out fold, so it is not "
        "validation-selected on the evaluated rows.",
        "",
        f"Machine-readable results: `{OUT_JSON.as_posix()}`.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Robustness check written to {OUT_MD}")


if __name__ == "__main__":
    main()
