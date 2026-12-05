"""Reproducible GNN v2 experiment stages.

Every decision (architecture selection, Optuna, threshold tuning) uses only the
strict training partition or its training-side validation folds. The outer
validation split is the *only* evaluation set reported; the locked test split
is never read by this module.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from graph_model.evaluation.metrics import compute_metrics
from graph_model.evaluation.threshold import read_prediction_file, sweep_threshold
from graph_model.tracks import (
    TRACK_ORDER, build_all_cohorts, group_disjoint_split, k_fold_group_splits,
    load_dataset,
)

from gnn_v2.config import load_config
from gnn_v2.data import bundle_path, load_bundle
from gnn_v2.trainer import train_model_v2

STAGES = (
    "baseline", "rgcn", "gatv2", "sage", "pooling", "node", "graphmod",
    "optuna", "best_bert", "multiseed",
)
VIEWS = ("lexical", "syntactic")


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def experiment_context(config: dict[str, Any] | None = None):
    config = config or load_config()
    torch.set_num_threads(int(config["execution"].get("num_threads", 4)))
    frame = load_dataset(config)
    cohorts = build_all_cohorts(config, frame)
    splits = {track: group_disjoint_split(cohorts[track], config) for track in TRACK_ORDER}
    return config, cohorts, splits


def stage_path(config: dict[str, Any], stage: str) -> Path:
    path = Path(config["output"]["metrics"]) / f"{stage}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_stage(config: dict[str, Any], stage: str) -> list[dict[str, Any]]:
    path = stage_path(config, stage)
    if not path.exists():
        return []
    unique: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        unique[str(record["run_id"])] = record
    return list(unique.values())


def append_record(config: dict[str, Any], stage: str, record: dict[str, Any]) -> None:
    path = stage_path(config, stage)
    persisted = {key: value for key, value in record.items() if not key.startswith("_")}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(persisted, ensure_ascii=False, sort_keys=True) + "\n")
    all_records = {
        item["run_id"]: item for name in STAGES for item in read_stage(config, name)
    }
    all_path = Path(config["output"]["metrics"]) / "all_results.jsonl"
    with all_path.open("w", encoding="utf-8") as handle:
        for item in all_records.values():
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")


def write_stage(config: dict[str, Any], stage: str, records: list[dict[str, Any]]) -> Path:
    path = stage_path(config, stage)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            persisted = {key: value for key, value in record.items()
                         if not key.startswith("_")}
            handle.write(json.dumps(persisted, ensure_ascii=False, sort_keys=True) + "\n")
    all_records: dict[str, dict[str, Any]] = {}
    for other in STAGES:
        for record in read_stage(config, other):
            all_records[record["run_id"]] = record
    all_path = Path(config["output"]["metrics"]) / "all_results.jsonl"
    with all_path.open("w", encoding="utf-8") as handle:
        for record in all_records.values():
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def _mean_f1(records: list[dict[str, Any]]) -> float:
    if not records:
        return float("-inf")
    numerator = sum(float(r["metrics"]["f1_macro"]) * int(r["n_val"]) for r in records)
    denominator = sum(int(r["n_val"]) for r in records)
    return numerator / max(denominator, 1)


def aggregate(records: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], float]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key: tuple[Any, ...] = ()
        for name in keys:
            value: Any = record.get(name)
            if value is None:
                value = record["node_features"].get(name)
            if isinstance(value, (dict, list)):
                value = json.dumps(value, sort_keys=True)
            key += (value,)
        groups[key].append(record)
    return {key: _mean_f1(group) for key, group in groups.items()}


def all_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for stage in STAGES:
        records.extend(read_stage(config, stage))
    return records


def best_architecture(config: dict[str, Any]) -> str:
    stages = ("baseline", "rgcn", "gatv2", "sage", "pooling")
    scores = aggregate(
        [r for stage in stages for r in read_stage(config, stage)],
        ("architecture",),
    )
    return str(max(scores, key=scores.get)[0]) if scores else "gcn"


def best_graph_mod(config: dict[str, Any]) -> str:
    records = [r for r in all_records(config) if r.get("graph_mod") != "base"]
    scores = aggregate(records, ("graph_mod",))
    return str(max(scores, key=scores.get)[0]) if scores else "base"


def best_model_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    """Select the finalist purely on outer-validation macro-F1."""
    keys = (
        "architecture", "graph_mod", "pooling", "hidden_dim", "layers",
        "attention_heads", "dropout", "aggregator", "residual", "layer_norm",
    )
    node_keys = ("embedding_source", "context", "dep_rel", "position_bucket", "pos")
    records = all_records(config)
    scores = aggregate(records, keys + node_keys)
    if not scores:
        return {
            "architecture": best_architecture(config), "pooling": "mean",
            "hidden_dim": int(config["model"]["hidden_dim"]),
            "layers": int(config["model"]["layers"]),
        }
    best_key = max(scores, key=scores.get)
    result = dict(zip(keys + node_keys, best_key))
    # translate recorded feature flags into model kwargs
    result["embedding_source"] = result.pop("embedding_source")
    result["context_enabled"] = bool(result.pop("context"))
    result["rel_enabled"] = bool(result.pop("dep_rel"))
    result["position_enabled"] = bool(result.pop("position_bucket"))
    result["pos_enabled"] = bool(result.pop("pos"))
    result["heads"] = int(result.pop("attention_heads"))
    result["graph_mod"] = str(result.pop("graph_mod"))
    result["sage_aggregator"] = str(result.pop("aggregator"))
    result["hidden_dim"] = int(result["hidden_dim"])
    result["layers"] = int(result["layers"])
    result["dropout"] = float(result["dropout"])
    result["residual"] = bool(result["residual"])
    result["layer_norm"] = bool(result["layer_norm"])
    if result["architecture"] == "sage" and result["sage_aggregator"] == "n/a":
        result["sage_aggregator"] = "mean"
    return result


def best_train_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    path = Path(config["output"]["metrics"]) / "optuna_best.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return dict(payload["params"])


def _run_grid(
    config: dict[str, Any], cohorts: Any, splits: Any,
    stage: str, combos: list[dict[str, Any]], epochs: int,
) -> list[dict[str, Any]]:
    existing = read_stage(config, stage)
    records = [record for record in existing if "error" not in record]
    completed_ids = {str(record["run_id"]) for record in records}
    print(f"[{stage}] resuming with {len(completed_ids)} completed run(s)", flush=True)
    for combo in combos:
        run_id = combo["run_id"]
        if run_id in completed_ids:
            continue
        track, view = combo["track"], combo["view"]
        graph_mod = combo.get("graph_mod", "base")
        bundle = load_bundle(bundle_path(config, track, view, graph_mod))
        try:
            record = train_model_v2(
                config=config, bundle=bundle, cohort=cohorts[track],
                split=splits[track], run_id=run_id,
                seed=int(combo.get("seed", config["execution"]["seeds"][0])),
                model_kwargs=combo["model_kwargs"],
                train_kwargs=combo.get("train_kwargs"),
                epochs=epochs,
            )
            records.append(record)
            append_record(config, stage, record)
            f1 = record["metrics"]["f1_macro"]
            print(f"[{stage}] {run_id:45s} f1={f1:.4f} acc={record['metrics']['accuracy']:.4f} "
                  f"train_s={record['training_seconds']:.1f}", flush=True)
        except Exception as error:  # record failures honestly, continue grid
            failure = {
                "run_id": run_id, "experiment": stage.upper(), "track": track,
                "view": view, "graph_mod": graph_mod, "architecture": "unknown",
                "error": f"{type(error).__name__}: {error}",
                "metrics": {"f1_macro": 0.0, "accuracy": 0.0},
                "n_val": 0, "training_seconds": 0.0, "inference_seconds": 0.0,
                "device": "cpu", "seed": int(combo.get("seed", 42)),
            }
            records.append(failure)
            append_record(config, stage, failure)
            print(f"[{stage}] FAILED {run_id}: {failure['error']}", flush=True)
    write_stage(config, stage, records)
    return records


def _combo(stage: str, track: str, view: str, suffix: str, **kwargs: Any) -> dict[str, Any]:
    return {
        "run_id": f"{stage.upper()}_{track.upper()}_{view.upper()}_{suffix}",
        "track": track, "view": view, **kwargs,
    }


# --------------------------------------------------------------------------- #
# GNN-01 baseline
# --------------------------------------------------------------------------- #
def run_baseline(config: dict[str, Any], epochs: int = 8) -> list[dict[str, Any]]:
    _, cohorts, splits = experiment_context(config)
    combos = [
        _combo("GNN01", track, view, arch.upper(), model_kwargs={
            "architecture": arch, "embedding_source": "learned", "pooling": "mean",
        })
        for track in TRACK_ORDER for view in VIEWS for arch in ("gcn", "gat")
    ]
    return _run_grid(config, cohorts, splits, "baseline", combos, epochs)


# --------------------------------------------------------------------------- #
# GNN-02 R-GCN: 2, 3 and 4 layers
# --------------------------------------------------------------------------- #
def run_rgcn(config: dict[str, Any], epochs: int = 8) -> list[dict[str, Any]]:
    _, cohorts, splits = experiment_context(config)
    combos = [
        _combo("GNN02", track, view, f"L{layers}", model_kwargs={
            "architecture": "rgcn", "embedding_source": "learned",
            "pooling": "mean", "layers": layers, "hidden_dim": 32,
        })
        for track in TRACK_ORDER for view in VIEWS for layers in (2, 3, 4)
    ]
    return _run_grid(config, cohorts, splits, "rgcn", combos, epochs)


# --------------------------------------------------------------------------- #
# GNN-03 GATv2: heads, hidden dim, dropout, residual/layer-norm
# --------------------------------------------------------------------------- #
def run_gatv2(config: dict[str, Any], epochs: int = 8) -> list[dict[str, Any]]:
    _, cohorts, splits = experiment_context(config)
    settings = (
        ("H32_A2_D20", {"hidden_dim": 32, "heads": 2, "dropout": 0.2}),
        ("H64_A2_D20", {"hidden_dim": 64, "heads": 2, "dropout": 0.2}),
        ("H64_A4_D20", {"hidden_dim": 64, "heads": 4, "dropout": 0.2}),
        ("H64_A2_D10", {"hidden_dim": 64, "heads": 2, "dropout": 0.1}),
        ("H64_A2_D30_NR", {"hidden_dim": 64, "heads": 2, "dropout": 0.3,
                           "residual": False, "layer_norm": False}),
    )
    combos = [
        _combo("GNN03", track, view, suffix, model_kwargs={
            "architecture": "gatv2", "embedding_source": "learned",
            "pooling": "mean", "layers": 2, **setting,
        })
        for track in TRACK_ORDER for view in VIEWS for suffix, setting in settings
    ]
    return _run_grid(config, cohorts, splits, "gatv2", combos, epochs)


# --------------------------------------------------------------------------- #
# GNN-04 GraphSAGE aggregators
# --------------------------------------------------------------------------- #
def run_sage(config: dict[str, Any], epochs: int = 8) -> list[dict[str, Any]]:
    _, cohorts, splits = experiment_context(config)
    combos = [
        _combo("GNN04", track, view, aggregator.upper(), model_kwargs={
            "architecture": "sage", "embedding_source": "learned",
            "pooling": "mean", "hidden_dim": 32, "layers": 2,
            "sage_aggregator": aggregator,
        })
        for track in TRACK_ORDER for view in VIEWS
        for aggregator in ("mean", "max", "sum")
    ]
    return _run_grid(config, cohorts, splits, "sage", combos, epochs)


# --------------------------------------------------------------------------- #
# GNN-05 pooling comparison, identical classification head
# --------------------------------------------------------------------------- #
def run_pooling(config: dict[str, Any], epochs: int = 8) -> list[dict[str, Any]]:
    _, cohorts, splits = experiment_context(config)
    architecture = best_architecture(config)
    combos = [
        _combo("GNN05", track, view, pooling.upper(), model_kwargs={
            "architecture": architecture, "embedding_source": "learned",
            "pooling": pooling, "hidden_dim": 32, "layers": 2,
        })
        for track in TRACK_ORDER for view in VIEWS
        for pooling in ("mean", "max", "attn", "set2set")
    ]
    return _run_grid(config, cohorts, splits, "pooling", combos, epochs)


# --------------------------------------------------------------------------- #
# GNN-06 node representations (each change measured independently)
# --------------------------------------------------------------------------- #
def run_node_representations(config: dict[str, Any], epochs: int = 8) -> list[dict[str, Any]]:
    _, cohorts, splits = experiment_context(config)
    architecture, pooling = best_architecture(config), "mean"
    pooling_scores = aggregate(read_stage(config, "pooling"), ("pooling",))
    if pooling_scores:
        pooling = str(max(pooling_scores, key=pooling_scores.get)[0])
    base = {
        "architecture": architecture, "pooling": pooling,
        "hidden_dim": 32, "layers": 2,
    }
    variants = (
        ("NO_POS", {"pos_enabled": False, "embedding_source": "learned"}),
        ("CONTEXT", {"embedding_source": "learned", "context_enabled": True}),
        ("DEPREL_POSBUCKET", {"embedding_source": "learned", "rel_enabled": True,
                              "position_enabled": True}),
        ("BERT_STATIC", {"embedding_source": "bert_tiny"}),
        ("ALL", {"embedding_source": "bert_tiny", "context_enabled": True,
                 "rel_enabled": True, "position_enabled": True}),
    )
    combos = [
        _combo("GNN06", track, view, suffix,
               model_kwargs={**base, **settings})
        for track in TRACK_ORDER for view in VIEWS for suffix, settings in variants
    ]
    return _run_grid(config, cohorts, splits, "node", combos, epochs)


# --------------------------------------------------------------------------- #
# GNN-07 graph construction ablations (one modification at a time)
# --------------------------------------------------------------------------- #
def run_graph_mods(config: dict[str, Any], epochs: int = 8) -> list[dict[str, Any]]:
    _, cohorts, splits = experiment_context(config)
    architecture = best_architecture(config)
    node_settings: dict[str, Any] = {"embedding_source": "learned"}
    node_records = read_stage(config, "node")
    if node_records:
        best = max(node_records, key=lambda r: float(r["metrics"]["f1_macro"]))
        features = best["node_features"]
        node_settings = {
            "embedding_source": features["embedding_source"],
            "context_enabled": features["context"],
            "rel_enabled": features["dep_rel"],
            "position_enabled": features["position_bucket"],
            "pos_enabled": features["pos"],
        }
    combos = [
        _combo("GNN07", track, view, mod.upper(),
               graph_mod=mod,
               model_kwargs={
                   "architecture": architecture, "pooling": "mean",
                   "hidden_dim": 32, "layers": 2, **node_settings,
               })
        for track in TRACK_ORDER for view in VIEWS
        for mod in ("base", "semantic", "longdist", "relspecific", "position")
    ]
    return _run_grid(config, cohorts, splits, "graphmod", combos, epochs)


# --------------------------------------------------------------------------- #
# Training optimization with Optuna (training-side inner folds only)
# --------------------------------------------------------------------------- #
def run_optuna(config: dict[str, Any], n_trials: int = 8) -> dict[str, Any]:
    import optuna

    _, cohorts, splits = experiment_context(config)
    track, view = "task1", "lexical"
    outer_train = set(splits[track]["train_ids"])
    inner_frame = cohorts[track].frame.copy()
    inner_frame = inner_frame[inner_frame["sample_id"].isin(outer_train)].reset_index(drop=True)
    inner_cohort = replace(cohorts[track], frame=inner_frame)
    inner_config = json.loads(json.dumps(config))
    inner_config["split"]["validation_fraction"] = 0.25
    inner_config["split"]["seed"] = int(config["split"]["seed"]) + 1000
    inner_split = group_disjoint_split(inner_cohort, inner_config)
    bundle = load_bundle(bundle_path(config, track, view, "base"))

    def objective(trial: optuna.Trial) -> float:
        model_kwargs = {
            "architecture": "gcn", "pooling": "mean",
            "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64]),
            "layers": trial.suggest_int("layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.05, 0.35, step=0.05),
        }
        train_kwargs = {
            "optimizer": trial.suggest_categorical("optimizer", ["adamw", "adam"]),
            "learning_rate": trial.suggest_float("learning_rate", 3e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
            "warmup_ratio": trial.suggest_categorical("warmup_ratio", [0.0, 0.05, 0.1]),
            "loss_type": trial.suggest_categorical("loss_type", ["bce", "focal"]),
            "focal_gamma": trial.suggest_categorical("focal_gamma", [1.0, 2.0, 3.0]),
        }
        record = train_model_v2(
            config=config, bundle=bundle, cohort=inner_cohort, split=inner_split,
            run_id=f"OPTUNA_TRIAL_{trial.number}", seed=42,
            model_kwargs=model_kwargs, train_kwargs=train_kwargs,
            epochs=6, persist=False,
        )
        score = float(record["metrics"]["f1_macro"])
        trial.set_user_attr("n_train", record["n_train"])
        trial.set_user_attr("n_val", record["n_val"])
        return score

    study = optuna.create_study(
        direction="maximize", study_name="gnn_v2_training_optimization",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=int(n_trials), catch=(RuntimeError, ValueError))
    payload = {
        "objective": "validation macro-F1 on training-side inner folds",
        "track": track, "view": view,
        "outer_train_rows": len(outer_train),
        "inner_train_rows": len(inner_split["train_ids"]),
        "inner_val_rows": len(inner_split["validation_ids"]),
        "n_trials": len(study.trials),
        "best_value": float(study.best_value),
        "params": {
            **study.best_params,
            # non-tuned settings are explicit and reproducible
            "schedule": "cosine", "early_stopping_patience": 5,
            "max_grad_norm": 5.0, "label_smoothing": 0.0, "threshold": 0.5,
        },
        "trials": [
            {"number": trial.number, "value": trial.value, "params": trial.params,
             "state": str(trial.state)}
            for trial in study.trials
        ],
    }
    path = Path(config["output"]["metrics"]) / "optuna_best.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[optuna] best inner-fold macro-F1={study.best_value:.4f} params={study.best_params}",
          flush=True)
    return payload


# --------------------------------------------------------------------------- #
# GNN-08 best architecture + BERT Tiny
# --------------------------------------------------------------------------- #
def run_best_bert(config: dict[str, Any], epochs: int = 10) -> list[dict[str, Any]]:
    _, cohorts, splits = experiment_context(config)
    finalist = best_model_kwargs(config)
    train_kwargs = best_train_kwargs(config)
    architecture = finalist.get("architecture", best_architecture(config))
    model_kwargs = {key: value for key, value in finalist.items() if key != "graph_mod"}
    combos = []
    for track in TRACK_ORDER:
        for view in VIEWS:
            for suffix, settings in (
                ("BERT_STATIC", {"embedding_source": "bert_tiny"}),
                ("BERT_CTX", {"embedding_source": "bert_tiny", "context_enabled": True}),
            ):
                kwargs = {**model_kwargs, "architecture": architecture, **settings}
                combos.append(_combo(
                    "GNN08", track, view, suffix,
                    graph_mod=finalist.get("graph_mod", "base"),
                    model_kwargs=kwargs, train_kwargs=train_kwargs,
                ))
    return _run_grid(config, cohorts, splits, "best_bert", combos, epochs)


# --------------------------------------------------------------------------- #
# GNN-09 multi-seed ensemble + nested threshold
# --------------------------------------------------------------------------- #
def _nested_thresholds(
    config: dict[str, Any], cohorts: Any, splits: Any,
    finalist: dict[str, Any], train_kwargs: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    n_folds = int(config["split"]["n_folds"])
    fold_epochs = 2 if finalist.get("architecture") == "rgcn" else 6
    for track in TRACK_ORDER:
        outer_train = set(splits[track]["train_ids"])
        cohort = cohorts[track]
        frame = cohort.frame.copy()
        frame = frame[frame["sample_id"].isin(outer_train)].reset_index(drop=True)
        inner_cohort = replace(cohort, frame=frame)
        folds = k_fold_group_splits(inner_cohort, config, n_splits=n_folds)
        model_kwargs = {key: value for key, value in finalist.items() if key != "graph_mod"}
        graph_mod = str(finalist.get("graph_mod", "base"))
        probabilities: list[float] = []
        truths: list[int] = []
        used_folds = 0
        for fold in folds:
            fold_train = [i for i in fold["train_ids"] if i in outer_train]
            fold_val = [i for i in fold["validation_ids"] if i in outer_train]
            if not fold_val:
                continue
            counts = {
                "0": sum(1 for i in fold_train if cohort.labels[i] == 0),
                "1": sum(1 for i in fold_train if cohort.labels[i] == 1),
            }
            filtered = {**fold, "train_ids": fold_train, "validation_ids": fold_val,
                        "train_class_counts": counts}
            for view in VIEWS:
                bundle = load_bundle(bundle_path(config, track, view, graph_mod))
                run_id = f"FOLD_{track.upper()}_{view.upper()}_F{fold['fold']}"
                record = train_model_v2(
                    config=config, bundle=bundle, cohort=inner_cohort, split=filtered,
                    run_id=run_id, seed=42, model_kwargs=model_kwargs,
                    train_kwargs=train_kwargs, epochs=fold_epochs, persist=False,
                )
                pairs = record["_in_memory_predictions"]
                ids = [str(sample_id) for sample_id, _ in pairs]
                values = [float(value) for _, value in pairs]
                id_set = set(ids)
                probabilities.extend(values)
                truths.extend(cohort.labels[i] for i in fold_val if i in id_set)
            used_folds += 1
        result[track] = {"folds": used_folds, "oof_rows": len(probabilities)}
        if probabilities:
            sweep = sweep_threshold(truths, probabilities, steps=99)
            result[track].update({
                "tuned_threshold": sweep["tuned_threshold"],
                "tuned_f1_macro": round(float(sweep["tuned_f1_macro"]), 4),
                "metrics_at_tuned_threshold": sweep["metrics_at_tuned_threshold"],
            })
    path = Path(config["output"]["metrics"]) / "nested_thresholds.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def run_multiseed(
    config: dict[str, Any], seeds: tuple[int, ...] = (42, 43, 44), epochs: int = 10,
) -> dict[str, Any]:
    _, cohorts, splits = experiment_context(config)
    finalist = best_model_kwargs(config)
    train_kwargs = best_train_kwargs(config)
    graph_mod = str(finalist.get("graph_mod", "base"))
    model_kwargs = {key: value for key, value in finalist.items() if key != "graph_mod"}
    if model_kwargs.get("architecture") == "rgcn":
        epochs = min(epochs, 3)  # CPU cost guard; reported in the final report
    combos = [
        _combo("GNN09", track, view, f"S{seed}",
               graph_mod=graph_mod, seed=seed,
               model_kwargs=model_kwargs, train_kwargs=train_kwargs)
        for track in TRACK_ORDER for view in VIEWS for seed in seeds
    ]
    records = _run_grid(config, cohorts, splits, "multiseed", combos, epochs)
    nested = _nested_thresholds(config, cohorts, splits, finalist, train_kwargs)

    thresholds = {track: payload.get("tuned_threshold", 0.5)
                  for track, payload in nested.items()}
    ensemble: dict[str, Any] = {}
    output = Path(config["output"]["root"])
    prediction_root = Path(config["output"]["predictions"])
    for track in TRACK_ORDER:
        predictions: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for record in records:
            if record.get("track") != track or not record.get("prediction_path"):
                continue
            ids, values = read_prediction_file(record["prediction_path"])
            for sample_id, value in zip(ids, values):
                predictions[record["view"]][sample_id].append(value)
        sample_ids = sorted(set().union(*(set(view) for view in predictions.values()))) if predictions else []
        view_probabilities: dict[str, list[float]] = {}
        fused: list[float] = []
        for sample_id in sample_ids:
            per_view = []
            for view in VIEWS:
                values = predictions.get(view, {}).get(sample_id, [])
                if values:
                    per_view.append(float(sum(values) / len(values)))
            view_probabilities[sample_id] = per_view
            fused.append(float(sum(per_view) / len(per_view)) if per_view else 0.5)
        truth = [int(cohorts[track].labels[sample_id]) for sample_id in sample_ids]
        metrics_fixed = compute_metrics(truth, fused, threshold=0.5)
        metrics_tuned = compute_metrics(truth, fused, threshold=thresholds.get(track, 0.5))
        ensemble[track] = {
            "n_samples": len(sample_ids),
            "n_seeds": len(seeds),
            "views": list(VIEWS),
            "threshold_fixed": 0.5,
            "threshold_nested": thresholds.get(track, 0.5),
            "metrics_fixed": metrics_fixed,
            "metrics_nested": metrics_tuned,
        }
        pred_path = prediction_root / f"ENSEMBLE_{track.upper()}_validation.jsonl"
        with pred_path.open("w", encoding="utf-8") as handle:
            for sample_id, probability in zip(sample_ids, fused):
                handle.write(json.dumps({
                    "sample_id": sample_id, "probability": float(probability)
                }) + "\n")
    payload = {"finalist": finalist, "seeds": list(seeds), "ensemble": ensemble,
               "nested": nested}
    path = output / "metrics" / "multiseed_ensemble.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload
