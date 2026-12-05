#!/usr/bin/env python
"""End-to-end CPU-only GNN pipeline for the four MVGR-AI 10000.csv tracks.

Stages
------
  audit      : print verified dataset/track/split facts (no writes)
  build      : build + validate both graph views, fit train-only vocabularies,
               persist PyG .pt bundles and split manifests
  prepare    : prepare experiment-feature bundles (e.g. --feature-mode aug)
  pilot      : tiny smoke run (default: task1, both views, GCN, 2 epochs)
  train      : full grid 4 tracks x 2 views x 3 architectures
  threshold  : validation-only decision-threshold sweep (no retraining)
  evaluate   : comparison tables + per-task reports from saved results
  report     : final technical report with real execution evidence
  all        : build -> pilot -> train -> threshold -> evaluate -> report

Variant CLI flags (--pooling, --use-edge-attr, --feature-mode, --variant) create
separate bundle/checkpoint/run IDs so baseline artifacts are never overwritten.
Model variants still use the same seeded splits and the same CPU-only trainer.

Evaluation is VALIDATION-ONLY. The test split stays locked; no test metrics are
produced. The device is explicitly CPU in every training call.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure CPU-only execution is explicit at process start.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
# Allow running as `python scripts/train_gnn.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graph_model.datasets.graph_loader import (  # noqa: E402
    make_loader,
    prepare_track_view,
    write_preparation_manifest,
)
from graph_model.evaluation.evaluate import (  # noqa: E402
    markdown_metric_table,
    write_prediction_file,
)
from graph_model.evaluation.threshold import (  # noqa: E402
    read_prediction_file,
    sweep_threshold,
)
from graph_model.graph_construction import persistence  # noqa: E402
from graph_model.models.embeddings import (  # noqa: E402
    SOURCES as EMBEDDING_SOURCES,
    embedding_matrix,
    vocabulary_tokens,
)
from graph_model.graph_construction.builder import build_graph_exports  # noqa: E402
from graph_model.graph_construction.validation import (  # noqa: E402
    validate_build,
    write_validation_report,
)
from graph_model.tracks import (  # noqa: E402
    TRACK_ORDER,
    build_all_cohorts,
    group_disjoint_split,
    load_config,
    load_dataset,
    split_manifest_payload,
    write_split_manifests,
)
from graph_model.training.trainer import set_seed, train_model  # noqa: E402


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def results_path(config: dict[str, Any]) -> Path:
    return Path(config["output"]["root"]) / "results.json"


def write_json(path: str | Path, payload: Any) -> Path:
    return persistence.write_json(path, payload)


def upsert_result(config: dict[str, Any], result: dict[str, Any]) -> None:
    """Persist one run immediately so a restart cannot lose finished work."""
    path = results_path(config)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    existing = [item for item in existing if item["run_id"] != result["run_id"]]
    write_json(path, existing + [result])


def enable_strict_mode(config: dict[str, Any]) -> str:
    """Route all artifacts to an isolated leakage-free experiment root."""
    config["split"]["link_source_rows"] = True
    config["split"]["link_near_duplicates"] = True
    base_root = Path(config["output"]["root"])
    strict_root = base_root / "strict"
    config["output"]["root"] = str(strict_root)
    for key in ("checkpoints", "predictions", "logs", "figures", "metrics", "manifests"):
        config["output"][key] = str(strict_root / Path(config["output"][key]).name)
    config["output"]["final_report"] = "reports/gnn/05_strict_implementation_report.md"
    pt_root = Path(config["graph"]["pt_root"]).parent
    config["graph"]["pt_root"] = str(pt_root / (Path(config["graph"]["pt_root"]).name + "_strict"))

    strict_manifests = strict_root / "manifests"
    strict_manifests.mkdir(parents=True, exist_ok=True)
    for name in ("graph_build_report.json",):
        source = base_root / "manifests" / name
        if source.exists():
            shutil.copyfile(source, strict_manifests / name)
    source = base_root / "graph_validation_report.json"
    if source.exists():
        shutil.copyfile(source, strict_root / "graph_validation_report.json")

    # Regenerate all_splits.json with the ACTUAL strict connected-component
    # splits (copying the default-split manifest would be misleading).
    from graph_model.tracks import build_all_cohorts, split_manifest_payload  # noqa: E402

    frame = load_dataset(config)
    cohorts = build_all_cohorts(config, frame)
    splits = {name: group_disjoint_split(cohorts[name], config) for name in cohorts}
    payload = {
        name: split_manifest_payload(cohorts[name], splits[name], config["dataset"]["sha256"])
        for name in cohorts
    }
    write_json(strict_manifests / "all_splits.json", payload)
    return str(strict_root)


def finalist_architectures(path: str | Path) -> dict[tuple[str, str], str]:
    """Best augedge architecture per track/view from a results JSON file."""
    candidates: dict[tuple[str, str], tuple[float, str]] = {}
    for result in json.loads(Path(path).read_text(encoding="utf-8")):
        match = re.match(
            r"^full_augedge_(task1|task2|task5|biscope_ai_only)_"
            r"(lexical|syntactic)_(gcn|sage|gat)_s\d+$",
            result["run_id"],
        )
        if not match:
            continue
        key = (match.group(1), match.group(2))
        score = float(result["metrics"]["f1_macro"])
        if key not in candidates or score > candidates[key][0]:
            candidates[key] = (score, match.group(3))
    return {key: architecture for key, (_, architecture) in candidates.items()}


def environment_info() -> dict[str, Any]:
    import torch
    import torch_geometric
    import spacy

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_geometric": torch_geometric.__version__,
        "spacy": spacy.__version__,
    }
    try:
        import psutil

        info["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
        info["rss_gb"] = round(psutil.Process().memory_info().rss / 1e9, 3)
    except Exception:  # pragma: no cover
        pass
    return info


def load_dataset_and_splits(config: dict[str, Any]) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    frame = load_dataset(config)
    cohorts = build_all_cohorts(config, frame)
    splits = {name: group_disjoint_split(cohort, config) for name, cohort in cohorts.items()}
    return frame, cohorts, splits


def pilot_ids(ids: list[str], labels: dict[str, int], n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    shuffled = list(ids)
    rng.shuffle(shuffled)
    return sorted(shuffled[:n])


def strip_arrays(result: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in result.items()
        if key not in {"best_sample_ids", "best_probabilities", "best_truths"}
    }


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #
def stage_audit(config: dict[str, Any]) -> None:
    frame, cohorts, splits = load_dataset_and_splits(config)
    print(f"dataset rows={len(frame)} sha256={config['dataset']['sha256']}")
    for name in TRACK_ORDER:
        if name not in cohorts:
            continue
        cohort = cohorts[name]
        split = splits[name]
        print(
            f"\n[{name}] target={cohort.spec.target_name} n={len(cohort.frame)} "
            f"classes={cohort.class_counts()} groups={cohort.frame['group_id'].nunique()} "
            f"human_controls_excluded={cohort.n_human_controls}"
        )
        print(
            f"  split: train={len(split['train_ids'])} val={len(split['validation_ids'])} "
            f"test={len(split['test_ids'])} (locked)"
        )
        print(f"  {cohort.spec.description}")


def stage_build(config: dict[str, Any]) -> None:
    frame, cohorts, splits = load_dataset_and_splits(config)

    split_payload = {
        name: split_manifest_payload(cohort, splits[name], config["dataset"]["sha256"])
        for name, cohort in cohorts.items()
    }
    write_json(Path(config["output"]["manifests"]) / "all_splits.json", split_payload)
    write_split_manifests(cohorts, config, frame)

    print("Building graph exports ...")
    build_report = build_graph_exports(config=config, frame=frame)
    validation = validate_build(config, build_report, frame[config["dataset"]["id_column"]])
    write_validation_report(validation, config)
    for view, item in validation["views"].items():
        print(
            f"  {view}: ok={item['ok']} records={item['records']} "
            f"empty={item['empty_graphs']} truncated={item['truncated_graphs']} "
            f"nodes={item['nodes']} edges={item['edges']}"
        )
    if not validation["overall_ok"]:
        raise RuntimeError("graph build validation failed; see graph_validation_report.json")

    prepared: dict[str, Any] = {}
    for name, cohort in cohorts.items():
        split = splits[name]
        labels = cohort.labels
        train_ids = split["train_ids"]
        all_ids = sorted(cohort.sample_ids)
        for view in config["graph"]["views"]:
            key = f"{name}|{view}"
            prepared[key] = prepare_track_view(
                config=config,
                build_report=build_report,
                track=name,
                view=view,
                train_ids=train_ids,
                all_ids=all_ids,
                labels=labels,
            )
            item = prepared[key]
            print(
                f"  prepared {key}: vocab={item['vocabulary_size']} "
                f"graphs={item['graphs_built']} empty={len(item['empty_graphs'])}"
            )
    write_preparation_manifest(config, prepared)
    write_json(Path(config["output"]["manifests"]) / "graph_build_report.json", build_report)
    print("Build stage complete.")


def stage_prepare(config: dict[str, Any]) -> None:
    """Prepare graph bundles for the requested feature mode (base or aug)."""
    feature_mode = config.get("_runtime", {}).get("feature_mode", "base")
    _, cohorts, splits = load_dataset_and_splits(config)
    build_report_path = Path(config["output"]["manifests"]) / "graph_build_report.json"
    if not build_report_path.exists():
        raise FileNotFoundError("run `build` stage first")
    build_report = json.loads(build_report_path.read_text(encoding="utf-8"))

    prepared: dict[str, Any] = {}
    for name, cohort in cohorts.items():
        split = splits[name]
        for view in config["graph"]["views"]:
            key = f"{name}|{view}"
            prepared[key] = prepare_track_view(
                config=config,
                build_report=build_report,
                track=name,
                view=view,
                train_ids=list(split["train_ids"]),
                all_ids=sorted(cohort.sample_ids),
                labels=cohort.labels,
                feature_mode=feature_mode,
            )
            item = prepared[key]
            print(
                f"  prepared {key} [{feature_mode}]: vocab={item['vocabulary_size']} "
                f"graphs={item['graphs_built']} pos_vocab={item['pos_vocab_size']} "
                f"features={','.join(item['numeric_features'])}"
            )
    suffix = "" if feature_mode == "base" else feature_mode
    write_preparation_manifest(config, prepared, suffix=suffix)
    print(f"Prepare stage complete ({feature_mode} bundles).")


def _run_grid(
    config: dict[str, Any],
    *,
    pilot: bool,
) -> list[dict[str, Any]]:
    frame, cohorts, splits = load_dataset_and_splits(config)
    build_report_path = Path(config["output"]["manifests"]) / "graph_build_report.json"
    if not build_report_path.exists():
        raise FileNotFoundError("run `build` stage first")
    build_report = json.loads(build_report_path.read_text(encoding="utf-8"))
    runtime = config.get("_runtime", {})
    feature_mode = runtime.get("feature_mode", "base")
    variant = runtime.get("variant", "base")
    skip_existing = bool(runtime.get("skip_existing", False))
    finalists: dict[tuple[str, str], str] = runtime.get("finalists", {})
    embedding_source = str(config["model"].get("embedding_source", "learned"))
    existing_ids = {
        item["run_id"]
        for item in (json.loads(results_path(config).read_text(encoding="utf-8"))
                     if results_path(config).exists() else [])
    }
    variant_part = "" if variant == "base" else f"{variant}_"
    print(
        f"[config] variant={variant} feature_mode={feature_mode} "
        f"pooling={config['model'].get('pooling', 'mean')} "
        f"use_edge_attr={bool(config['model'].get('use_edge_attr', False))}"
    )

    if pilot:
        pilot_cfg = config["pilot"]
        tracks = list(pilot_cfg["tracks"])
        views = list(pilot_cfg["views"])
        architectures = list(pilot_cfg["architectures"])
        epochs = int(pilot_cfg["epochs"])
        tag = "pilot"
    else:
        tracks = list(cohorts)
        views = list(config["graph"]["views"])
        architectures = list(config["model"]["architectures"])
        epochs = None
        tag = "full"

    set_seed(int(config["split"]["seed"]))
    results: list[dict[str, Any]] = []
    batch_size = int(config["training"]["batch_size"])
    num_workers = int(config["execution"].get("num_workers", 0))

    for track in tracks:
        cohort = cohorts[track]
        split = splits[track]
        labels = cohort.labels
        train_ids = list(split["train_ids"])
        val_ids = list(split["validation_ids"])
        if pilot:
            train_ids = pilot_ids(train_ids, labels, int(config["pilot"]["train_size"]),
                                  int(config["split"]["seed"]))
            val_ids = pilot_ids(val_ids, labels, int(config["pilot"]["val_size"]),
                                int(config["split"]["seed"]))
            train_counts = {
                "0": sum(labels[i] == 0 for i in train_ids),
                "1": sum(labels[i] == 1 for i in train_ids),
            }
        else:
            train_counts = split["train_class_counts"]

        for view in views:
            bundle_path = persistence.artifact_path(config, track, view, feature_mode=feature_mode)
            bundle = persistence.load_graph_bundle(bundle_path)
            train_loader = make_loader(bundle, train_ids, labels, batch_size=batch_size,
                                       shuffle=True, num_workers=num_workers)
            val_loader = make_loader(bundle, val_ids, labels, batch_size=batch_size,
                                     shuffle=False, num_workers=num_workers)
            pretrained_embeddings = None
            if embedding_source != "learned":
                suffix = "" if feature_mode == "base" else f"_{feature_mode}"
                vocab_path = (
                    Path(config["output"]["root"]) / "vocabularies"
                    / f"{track}_{view}_vocab{suffix}.json"
                )
                pretrained_embeddings = embedding_matrix(
                    tokens=vocabulary_tokens(vocab_path),
                    embedding_dim=int(config["model"]["embedding_dim"]),
                    source=embedding_source,
                    cache_dir=Path(config["output"]["root"]) / "embeddings",
                    cache_key=str(bundle["vocabulary_sha256"]),
                )
            rel_vocab_size = int(bundle.get("rel_vocab_size", 1))
            if rel_vocab_size <= 1 and view == "syntactic":
                candidates = [
                    int(graph.edge_rel.max()) + 1
                    for graph in bundle["graphs"].values()
                    if hasattr(graph, "edge_rel") and graph.edge_rel.numel() > 0
                ]
                rel_vocab_size = max(candidates) if candidates else 1
            model_kwargs = {
                "track": track,
                "view": view,
                "feature_mode": feature_mode,
                "vocabulary_size": int(bundle["vocabulary_size"]),
                "vocabulary_sha256": bundle["vocabulary_sha256"],
                "graph_build_id": bundle["graph_build_id"],
                "numeric_feature_count": len(bundle["numeric_features"]),
                "pos_vocab_size": int(bundle.get("pos_vocab_size", 1)),
                "pretrained_embeddings": pretrained_embeddings,
                "rel_vocab_size": rel_vocab_size,
            }
            for architecture in architectures:
                allowed = finalists.get((track, view))
                if allowed and architecture != allowed:
                    continue
                run_id = (
                    f"{tag}_{variant_part}{track}_{view}_{architecture}_"
                    f"s{config['split']['seed']}"
                )
                checkpoint_file = Path(config["output"]["checkpoints"]) / f"{run_id}.pt"
                prediction_file = Path(config["output"]["predictions"]) / f"{run_id}_validation.jsonl"
                if (
                    skip_existing and run_id in existing_ids
                    and checkpoint_file.exists() and prediction_file.exists()
                ):
                    print(f"[skip] {run_id} already complete")
                    continue
                print(f"[train] {run_id} train={len(train_loader.dataset)} val={len(val_loader.dataset)}")
                result = train_model(
                    config=config,
                    model_kwargs={**model_kwargs, "architecture": architecture},
                    train_loader=train_loader,
                    val_loader=val_loader,
                    run_id=run_id,
                    class_names=list(cohort.spec.class_names),
                    train_class_counts=train_counts,
                    seed=int(config["split"]["seed"]),
                    epochs=epochs,
                )
                write_prediction_file(
                    prediction_file,
                    sample_ids=result.pop("best_sample_ids"),
                    probabilities=result.pop("best_probabilities"),
                )
                result.pop("best_truths", None)
                results.append(result)
                upsert_result(config, result)
                metrics = result["metrics"]
                print(
                    f"        best_epoch={result['best_epoch']} macroF1={metrics['f1_macro']:.4f} "
                    f"balAcc={metrics['balanced_accuracy']:.4f} "
                    f"ROC-AUC={metrics['roc_auc'] if metrics['roc_auc'] is not None else 'undefined'}"
                )

    existing: list[dict[str, Any]] = []
    if results_path(config).exists():
        existing = json.loads(results_path(config).read_text(encoding="utf-8"))
    existing = [item for item in existing if item["run_id"] not in {r["run_id"] for r in results}]
    write_json(results_path(config), existing + results)
    return results


def stage_pilot(config: dict[str, Any]) -> None:
    results = _run_grid(config, pilot=True)
    write_json(Path(config["output"]["root"]) / "pilot_results.json", results)
    print("Pilot complete.")


def stage_train(config: dict[str, Any]) -> None:
    _run_grid(config, pilot=False)
    print("Full training grid complete.")


def stage_threshold(config: dict[str, Any]) -> None:
    """Select an operating threshold on validation only; no retraining."""
    results_path_local = results_path(config)
    results = json.loads(results_path_local.read_text(encoding="utf-8"))
    _, cohorts, _ = load_dataset_and_splits(config)
    curves_dir = Path(config["output"]["root"]) / "threshold_curves"
    curves_dir.mkdir(parents=True, exist_ok=True)

    n_selected = 0
    for result in results:
        prediction_file = Path(config["output"]["predictions"]) / (
            f"{result['run_id']}_validation.jsonl"
        )
        if not prediction_file.exists():
            print(f"[warn] missing predictions for {result['run_id']}; skipped")
            continue
        sample_ids, probabilities = read_prediction_file(prediction_file)
        labels = cohorts[result["track"]].labels
        truth = [labels[sample_id] for sample_id in sample_ids]
        tuning = sweep_threshold(truth, probabilities)
        result["tuned_threshold"] = tuning["tuned_threshold"]
        result["metrics_at_tuned_threshold"] = tuning["metrics_at_tuned_threshold"]
        result["tuned_f1_macro"] = tuning["tuned_f1_macro"]
        write_json(curves_dir / f"{result['run_id']}_sweep.json", tuning)
        n_selected += 1

    write_json(results_path_local, results)
    print(f"Validation thresholds selected for {n_selected} runs.")

    # Refresh comparison tables so tuned numbers are visible alongside fixed 0.5.
    stage_evaluate(config)


def stage_evaluate(config: dict[str, Any]) -> None:
    results = json.loads(results_path(config).read_text(encoding="utf-8"))
    rows = []
    for result in results:
        metrics = result["metrics"]
        rows.append({
            "run_id": result["run_id"],
            "track": result["track"],
            "view": result["view"],
            "architecture": result["architecture"],
            "n_train": result["n_train"],
            "n_val": result["n_val"],
            "f1_macro": metrics["f1_macro"],
            "f1_weighted": metrics["f1_weighted"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "accuracy": metrics["accuracy"],
        })
    comparison = markdown_metric_table(rows)
    tuned_rows = [
        row for row in results if "tuned_threshold" in row
    ]
    tuned_text = ""
    if tuned_rows:
        tuned_columns = [
            "run_id", "track", "view", "architecture", "threshold@0.5_f1",
            "tuned_threshold", "tuned_f1_macro", "tuned_balanced_accuracy", "tuned_roc_auc",
        ]
        tuned_lines = ["| " + " | ".join(tuned_columns) + " |",
                       "|" + "|".join(["---"] * len(tuned_columns)) + "|"]
        for row in tuned_rows:
            at_tuned = row.get("metrics_at_tuned_threshold", {})
            values = [
                row["run_id"], row["track"], row["view"], row["architecture"],
                f"{row['metrics']['f1_macro']:.4f}",
                f"{row['tuned_threshold']:.2f}",
                f"{row['tuned_f1_macro']:.4f}",
                f"{at_tuned.get('balanced_accuracy', 0):.4f}",
                "undefined" if at_tuned.get("roc_auc") is None else f"{at_tuned['roc_auc']:.4f}",
            ]
            tuned_lines.append("| " + " | ".join(values) + " |")
        tuned_text = (
            "\n## Validation-selected decision thresholds\n\n"
            "`tuned_*` metrics are measured on the same validation split used to "
            "select the threshold (validation-selected, not an independent estimate).\n\n"
            + "\n".join(tuned_lines) + "\n"
        )

    comparison_path = Path(config["output"]["root"]) / "architecture_comparison.md"
    comparison_path.write_text(
        "# GNN architecture comparison (validation only)\n\n"
        "`roc_auc`/`pr_auc` = `undefined` when a validation class is absent.\n\n"
        + comparison + "\n" + tuned_text,
        encoding="utf-8",
    )

    per_task_dir = Path(config["output"]["root"]) / "per_task"
    per_task_dir.mkdir(parents=True, exist_ok=True)
    _, cohorts, _ = load_dataset_and_splits(config)
    for track in TRACK_ORDER:
        track_results = [r for r in results if r["track"] == track]
        if not track_results:
            continue
        lines = [
            f"# {track} — GNN validation report",
            "",
            f"Target: `{cohorts[track].spec.target_name}` "
            f"({', '.join(cohorts[track].spec.class_names)}).",
            f"Definition: {cohorts[track].spec.description}",
            "",
            markdown_metric_table([
                row for row in rows if row["track"] == track
            ]),
            "",
        ]
        for result in track_results:
            metrics = result["metrics"]
            lines += [
                f"## `{result['run_id']}`",
                "",
                f"- best epoch: {result['best_epoch']} / {result['epochs_completed']} "
                f"(early stop: {result['stopped_early']})",
                f"- train / validation rows: {result['n_train']} / {result['n_val']}",
                f"- duration: {result['duration_seconds']} s; device: CPU",
                f"- checkpoint: `{result['checkpoint']['path']}` "
                f"(sha256 `{result['checkpoint']['sha256']}`)",
                f"- confusion matrix (rows=true, cols=predicted): `{metrics['confusion_matrix']}`",
                "",
            ]
        (per_task_dir / f"{track}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Evaluation artifacts written to {config['output']['root']}")


def stage_report(config: dict[str, Any]) -> None:
    results = json.loads(results_path(config).read_text(encoding="utf-8"))
    build_report = json.loads(
        (Path(config["output"]["manifests"]) / "graph_build_report.json").read_text(encoding="utf-8")
    )
    validation = json.loads(
        (Path(config["output"]["root"]) / "graph_validation_report.json").read_text(encoding="utf-8")
    )
    prep_path = Path(config["output"]["manifests"]) / "dataset_preparation.json"
    if not prep_path.exists():
        prep_path = Path(config["output"]["manifests"]) / "dataset_preparation_aug.json"
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    splits = json.loads(
        (Path(config["output"]["manifests"]) / "all_splits.json").read_text(encoding="utf-8")
    )
    env = environment_info()
    _, cohorts, _ = load_dataset_and_splits(config)

    total_seconds = round(sum(r["duration_seconds"] for r in results), 2)
    lines: list[str] = [
        "# MVGR-AI — GNN Branch Implementation & Validation Report",
        "",
        "**Stage:** independent CPU-only GNN pipeline (no deterministic+GNN hybrid).  ",
        "**Evaluation policy:** validation only. Test split is locked and was not evaluated.  ",
        f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. Implemented architecture",
        "",
        "A single-view graph classifier: learned token embedding (dim 32) concatenated with "
        "label-free numeric node features, projected to 64 dimensions, passed through two graph "
        "convolution layers (GCN / GraphSAGE / GAT) with LayerNorm, ReLU and dropout 0.2, globally "
        "pooled, then classified by a small MLP to one binary logit. Baseline features are four "
        "label-free flags (stopword, punctuation, normalized position, normalized degree); the "
        "`aug` variant adds mean incident edge weight and distance plus a POS-tag embedding whose "
        "vocabulary is fitted on training records only. Poolings compared: mean (baseline), "
        "mean+max projection, and learned attention gating. Token embeddings can be learned "
        "from scratch or frozen `bert_tiny` WordPiece-mean vectors (128d, cached per training "
        "vocabulary); dependency relation labels can be embedded and aggregated at head tokens. "
        "Loss is `BCEWithLogitsLoss` (optionally focal with label smoothing) with positive weight "
        "derived from training labels only; optimizer is Adam (lr 0.001).",
        "",
        "Lexical and syntactic views are trained independently. Lexical co-occurrence edges are "
        "expanded in both directions (the relation is undirected). Syntactic dependency edges keep "
        "their directed head→child orientation — the legacy symmetrizing dataset path is not used. "
        "Dependency labels and edge attributes are retained on each `Data` object; baseline GCN and "
        "GraphSAGE do not consume them, and GAT can optionally use edge attributes via `edge_dim`. "
        "This is a documented limitation of the three baseline operators, not a silent graph change.",
        "",
        "## 2. Graph construction",
        "",
        f"- Graph spec: `{build_report['graph_spec_version']}`, tokenizer `{build_report['tokenizer_version']}`.",
        f"- Pipeline build id: `{build_report['pipeline_build_id']}`.",
        f"- Dataset SHA-256: `{build_report['dataset_sha256']}`.",
        f"- Views: {', '.join(build_report['views'])}; samples: {build_report['n_samples']}.",
        "",
    ]
    for view, item in validation["views"].items():
        manifest = build_report["manifests"][view]
        lines.append(
            f"- `{view}` view: build `{manifest['graph_build_id']}`, "
            f"{item['records']} records, {item['empty_graphs']} empty, "
            f"{item['truncated_graphs']} truncated, {item['nodes']} nodes, {item['edges']} edges, "
            f"validation `ok={item['ok']}",
        )
        lines[-1] += "`."
    lines += [
        "",
        "Equivalent structural contract checks (`fast_validate_record`, matching the graph "
        "schema invariants without per-record jsonschema disk reloads) passed for every "
        "record; no protected metadata keys appear in any graph record; no duplicate, missing "
        "or extra sample IDs were found. All exports are ignored by Git.",
        "",
        "## 3. Cohorts and family-disjoint splits",
        "",
        f"Method: `{splits['task1']['method']}` with seed `{splits['task1']['seed']}`, "
        f"validation fraction `{splits['task1']['validation_fraction']}`. "
        "All variants sharing a `group_id` stay in one partition. Test is empty/locked.",
        "",
        "| Track | Target | Rows | Class 0 | Class 1 | Groups | Train | Validation | Human controls excluded |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in TRACK_ORDER:
        if name not in cohorts:
            continue
        cohort = cohorts[name]
        counts = cohort.class_counts()
        split = splits[name]
        lines.append(
            f"| {name} | `{cohort.spec.target_name}` | {len(cohort.frame)} | "
            f"{counts[cohort.spec.class_names[0]]} | {counts[cohort.spec.class_names[1]]} | "
            f"{cohort.frame['group_id'].nunique()} | {len(split['train_ids'])} | "
            f"{len(split['validation_ids'])} | {cohort.n_human_controls} |"
        )
    lines += [
        "",
        "Task 5 is a confounded human-original vs deep-AI-paraphrase contrast. BiScope primary "
        "training uses only AI label=1 rows; the 250 human rows are excluded and reported as "
        "separate controls, never trained as `original` in the paraphrase-status target.",
        "",
        "## 4. Environment",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    for key, value in env.items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        f"Total measured training wall time across {len(results)} runs: **{total_seconds} s**. "
        "RSS is sampled at process end where psutil is available.",
        "",
        "## 5. Results (validation only)",
        "",
        "See `reports/gnn/generated/architecture_comparison.md` for the full comparison and "
        "`reports/gnn/generated/per_task/` for class-wise metrics, confusion matrices, loss curves "
        "and checkpoint hashes. No ROC-AUC/PR-AUC value is reported when a validation split lacks "
        "one of the classes.",
        "",
        "Best full-grid run by validation macro-F1 for each track/view:",
        "",
        "| Track | View | Best architecture | Features | Pooling | Edge attrs | Macro-F1 | Balanced accuracy | ROC-AUC |",
        "|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for track in TRACK_ORDER:
        for view in config["graph"]["views"]:
            candidates = [
                r for r in results
                if r["track"] == track and r["view"] == view and r["run_id"].startswith("full_")
            ]
            if not candidates:
                continue
            best = max(candidates, key=lambda r: r["metrics"]["f1_macro"])
            metrics = best["metrics"]
            auc = metrics["roc_auc"]
            auc_text = "undefined" if auc is None else f"{auc:.4f}"
            lines.append(
                f"| {track} | {view} | {best['architecture']} | "
                f"{best.get('feature_mode', 'base')} | {best.get('pooling', 'mean')} | "
                f"{'yes' if best.get('use_edge_attr') else 'no'} | "
                f"{metrics['f1_macro']:.4f} | {metrics['balanced_accuracy']:.4f} | {auc_text} |"
            )
    tuned_full = [
        r for r in results
        if r["run_id"].startswith("full_") and "tuned_f1_macro" in r
    ]
    if tuned_full:
        gains = [r["tuned_f1_macro"] - r["metrics"]["f1_macro"] for r in tuned_full]
        best_gain_run = max(tuned_full, key=lambda r: r["tuned_f1_macro"] - r["metrics"]["f1_macro"])
        lines += [
            "",
            "### Validation-selected decision thresholds (Tier 1, no retraining)",
            "",
            f"A 99-point sweep maximized validation macro-F1 for each of {len(tuned_full)} "
            f"full-grid checkpoints. Mean change from the fixed 0.5 operating point: "
            f"**{sum(gains) / len(gains):+.4f}** macro-F1 "
            f"(range {min(gains):+.4f} to {max(gains):+.4f}). Largest gain: "
            f"`{best_gain_run['run_id']}` "
            f"({best_gain_run['metrics']['f1_macro']:.4f} → "
            f"{best_gain_run['tuned_f1_macro']:.4f} at threshold "
            f"{best_gain_run['tuned_threshold']:.2f}). Fixed-0.5 and tuned numbers are reported "
            "side by side in `architecture_comparison.md`; tuned values are selected on the same "
            "validation split and are therefore optimistic estimates, not independent results.",
        ]

    pilot_rows = [r for r in results if r["run_id"].startswith("pilot_")]
    if pilot_rows:
        lines += [
            "",
            "### Variant pilots (task1, 2 epochs)",
            "",
            "| Run | Features | Pooling | Edge attrs | Macro-F1 | Balanced accuracy |",
            "|---|---|---|---|---:|---:|",
        ]
        for r in sorted(pilot_rows, key=lambda item: item["run_id"]):
            lines.append(
                f"| `{r['run_id']}` | {r.get('feature_mode', 'base')} | "
                f"{r.get('pooling', 'mean')} | {'yes' if r.get('use_edge_attr') else 'no'} | "
                f"{r['metrics']['f1_macro']:.4f} | {r['metrics']['balanced_accuracy']:.4f} |"
            )
        lines.append(
            "Pilots are small-sample smoke gates (256 train / 128 validation rows), so "
            "differences below roughly 0.02 macro-F1 are not treated as reliable evidence."
        )

    leakage_dir = Path("reports/gnn")
    if (leakage_dir / "02_leakage_audit.md").exists():
        lines += [
            "",
            "## 5b. Leakage audit and robustness",
            "",
            "See `reports/gnn/02_leakage_audit.md` and `reports/gnn/02_leakage_audit_strict.md`. "
            "The default `group_id` split leaked paired source rows (task1 5, task2 2, task5 24) "
            "and three near-duplicate BiScope original/paraphrase pairs across train/validation. "
            "A strict connected-component split (link `source_row_id` and near-identical text) "
            "reduces all of these to zero. No metadata column is used as a model feature.",
        ]
        strict_check = leakage_dir / "generated" / "strict_results.json"
        if strict_check.exists():
            strict_rows = json.loads(strict_check.read_text(encoding="utf-8"))
            deltas = [r["metrics"]["f1_macro"] - r["baseline_f1_macro"] for r in strict_rows]
            lines += [
                "",
                f"Leakage-control retraining (`reports/gnn/03_strict_split_check.md`) across "
                f"{len(strict_rows)} track/view best-model pairs changed macro-F1 by "
                f"{sum(deltas) / len(deltas):+.4f} on average "
                f"(range {min(deltas):+.4f} to {max(deltas):+.4f}); the default-split numbers "
                "above are therefore optimistic, especially for BiScope.",
            ]
        ensemble_json = results_path(config).parent / "ensemble_results.json"
        strict_ensemble = "strict" in Path(config["output"]["root"]).parts
        ensemble_md = "reports/gnn/07_strict_ensemble_check.md" if strict_ensemble else "reports/gnn/04_ensemble_check.md"
        if (Path(ensemble_md)).exists() and ensemble_json.exists():
            ensemble_rows = json.loads(ensemble_json.read_text(encoding="utf-8"))
            two_view = [row for row in ensemble_rows if row["view"] == "lexical+syntactic"]
            lines += [
                "",
                f"Validation-only probability ensembling across architectures/views is reported "
                f"in `{ensemble_md}` (fixed 0.5 and tuned thresholds shown "
                f"separately). Two-view ensembles:",
                "",
                "| Track | Variant | Fixed-0.5 macro-F1 | Tuned macro-F1 |",
                "|---|---|---:|---:|",
            ]
            for row in sorted(two_view, key=lambda item: (item["track"], item["variant"])):
                lines.append(
                    f"| {row['track']} | {row['variant']} | "
                    f"{row['fixed']['f1_macro']:.4f} | {row['tuned']['tuned_f1_macro']:.4f} |"
                )

    # --- Six-requested robustness/modeling experiments (strict root) ---
    strict_results_file = Path("reports/gnn/generated/strict/results.json")
    experiment_variants = ("strictaugedge", "embbert", "edgerel", "focal")
    by_key: dict[tuple[str, str, str], dict[str, float]] = {}
    variant_label = {
        "strictaugedge": "strict augedge",
        "embbert": "frozen bert-tiny",
        "edgerel": "dep-label emb",
        "focal": "focal+smooth",
    }
    ablation_results = (
        json.loads(strict_results_file.read_text(encoding="utf-8"))
        if strict_results_file.exists() else []
    )
    for result in ablation_results:
        match = re.match(
            r"^full_(strictaugedge|embbert|edgerel|focal)_"
            r"(task1|task2|task5|biscope_ai_only)_"
            r"(lexical|syntactic)_(gcn|sage|gat)_s\d+$",
            result["run_id"],
        )
        if match:
            variant, track, view, architecture = match.groups()
            by_key.setdefault((track, view, architecture), {})[variant] = (
                result["metrics"]["f1_macro"]
            )
    if by_key:
        lines += [
            "",
            "## 5c. Strict-split finalists and modeling ablations",
            "",
            "All rows below use the leakage-free connected-component split, the augedge "
            "feature/edge-attribute setting, and the SAME finalist architecture per track/view. "
            "The only difference from `strict augedge` is the named modeling change. "
            "Fixed-0.5 validation macro-F1 is shown (tuning is reported separately).",
            "",
            "| Track | View | Arch | " + " | ".join(variant_label.values()) + " |",
            "|---|---|---|---|---|---|---|",
        ]
        for (track, view, architecture), scores in sorted(by_key.items()):
            cells = []
            for variant in experiment_variants:
                value = scores.get(variant)
                cells.append("—" if value is None else f"{value:.4f}")
            lines.append(f"| {track} | {view} | {architecture} | " + " | ".join(cells) + " |")
        for variant in experiment_variants[1:]:
            paired = [
                scores[variant] - scores["strictaugedge"]
                for scores in by_key.values()
                if variant in scores and "strictaugedge" in scores
            ]
            if paired:
                lines.append(
                    f"- `{variant_label[variant]}` mean paired change vs strict augedge: "
                    f"**{sum(paired) / len(paired):+.4f}** over {len(paired)} matched track/view "
                    f"runs (range {min(paired):+.4f} to {max(paired):+.4f})."
                )

    robustness_file = Path(config["output"]["root"]) / "robustness_results.json"
    if not robustness_file.exists():
        robustness_file = Path("reports/gnn/generated/robustness_results.json")
    if robustness_file.exists():
        robust_rows = json.loads(robustness_file.read_text(encoding="utf-8"))
        lines += [
            "",
            "## 5d. Multi-seed, group k-fold and nested threshold selection",
            "",
            "| Track | Check | Runs | Mean run macro-F1 | Pooled fixed-0.5 | Pooled tuned | Nested threshold |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in robust_rows:
            mean_key = "mean_seed_f1" if row["check"] == "multi_seed" else "mean_fold_f1"
            nested = (
                f"{row['nested_threshold_f1']:.4f}" if "nested_threshold_f1" in row else "n/a"
            )
            lines.append(
                f"| {row['track']} | {row['check']} | {row['n_runs']} | "
                f"{row[mean_key]:.4f} | {row['fixed']['f1_macro']:.4f} | "
                f"{row['tuned']['tuned_f1_macro']:.4f} | {nested} |"
            )
        lines += [
            "",
            "The nested threshold is selected on the other folds' out-of-fold probabilities "
            "and applied to the held-out fold, so it is not fitted on the rows it evaluates. "
            "Full details: `reports/gnn/06_robustness_check.md`.",
        ]

    pilot_count = sum(1 for r in results if r["run_id"].startswith("pilot_"))
    full_count = sum(1 for r in results if r["run_id"].startswith("full_"))
    lines += [
        "",
        f"- Pilot runs recorded: {pilot_count}",
        f"- Full-grid runs recorded: {full_count}",
        "",
        "## 6. Reproduction commands",
        "",
        "```powershell",
        "cd 'C:\\Users\\kusha\\OneDrive\\Documents\\MVGR-AI'",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage audit",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage build",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage pilot",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage train",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage threshold",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage evaluate",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage report",
        "",
        "# Tier 1 variants (distinct run IDs; baseline checkpoints are preserved)",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage prepare --feature-mode aug --variant aug",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage pilot --pooling mean_max --variant poolmm",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage train --pooling mean_max --variant poolmm",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage train --feature-mode aug --use-edge-attr --variant augedge",
        "",
        "# Leakage-free strict split + modeling ablations + robustness",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage prepare --strict-split --feature-mode aug --variant strictaugedge",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage train --strict-split --feature-mode aug --use-edge-attr --variant strictaugedge --finalists-from reports/gnn/generated/results.json",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage train --strict-split --feature-mode aug --use-edge-attr --variant embbert --embedding-source bert_tiny --finalists-from reports/gnn/generated/results.json",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage train --strict-split --feature-mode aug --use-edge-attr --variant edgerel --use-edge-rel --finalists-from reports/gnn/generated/results.json",
        ".\\.venv\\Scripts\\python.exe scripts/train_gnn.py --stage train --strict-split --feature-mode aug --use-edge-attr --variant focal --loss-type focal --label-smoothing 0.05 --finalists-from reports/gnn/generated/results.json",
        ".\\.venv\\Scripts\\python.exe scripts/robustness_check.py",
        ".\\.venv\\Scripts\\python.exe scripts/ensemble_check.py --strict",
        ".\\.venv\\Scripts\\python.exe scripts/verify_gnn_artifacts.py",
        "```",
        "",
        "## 7. Limitations",
        "",
        "- CPU only; no CUDA/GPU was requested or reported.",
        "- Validation-only. Architecture/checkpoint selection never used test data; no test metrics exist.",
        "- The main grids use a single seed (42); seed variance is quantified separately by the 3-seed / 3-fold robustness check on strict finalists, and full-cohort training remains out of scope.",
        "- Validation-selected thresholds are fitted on the same validation split used for checkpoint selection; treat them as optimistic. Nested (cross-fold) threshold selection is reported separately and is the unbiased estimate.",
        "- GAT consumes edge attributes through `edge_dim` and GCN through `edge_weight`; GraphSAGE has no edge-attribute path and can only benefit from them indirectly through augmented node features. Dependency labels are consumed by every operator through a separate head-token aggregated embedding, not through operator-specific edge-attribute paths.",
        "- Frozen `bert_tiny` embeddings are pretrained on generic text and are not task-fine-tuned; the cached matrix is derived only from `vocab.txt`, `pytorch_model.bin` and the training-fitted vocabulary, so no labels enter it.",
        "- POS vocabulary is fitted on training records only; `text_type` is never a model feature and is used solely to define the BiScope AI-only cohort.",
        "- Task 5 confounds authorship and paraphrase condition; BiScope has no validated source-family lineage beyond `group_id`.",
        "- No deterministic features are combined with GNN embeddings; the hybrid model is a separate future stage.",
        "",
    ]
    report_path = Path(config["output"]["final_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Final report written to {report_path}")


STAGES = {
    "audit": stage_audit,
    "build": stage_build,
    "prepare": stage_prepare,
    "pilot": stage_pilot,
    "train": stage_train,
    "threshold": stage_threshold,
    "evaluate": stage_evaluate,
    "report": stage_report,
}

POOLING_CHOICES = ("mean", "mean_max", "attn")
FEATURE_MODE_CHOICES = ("base", "aug")
ARCHITECTURE_CHOICES = ("gcn", "sage", "gat")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all", choices=[*STAGES, "all"])
    parser.add_argument("--config", default="configs/gnn_config.yaml")
    parser.add_argument("--pooling", choices=POOLING_CHOICES, default=None,
                        help="graph pooling variant (default: config model.pooling)")
    parser.add_argument("--use-edge-attr", action="store_true",
                        help="GAT edge_dim / GCN edge_weight; SAGE has no edge-attribute path")
    parser.add_argument("--feature-mode", choices=FEATURE_MODE_CHOICES, default=None,
                        help="base node features, or aug = base + edge statistics + POS")
    parser.add_argument("--variant", default=None,
                        help="required run-ID suffix for any non-baseline setting")
    parser.add_argument("--pilot-architectures", nargs="+", choices=ARCHITECTURE_CHOICES,
                        default=None, help="override pilot architectures (e.g. gat)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip runs whose result, checkpoint and predictions already exist")
    parser.add_argument("--strict-split", action="store_true",
                        help="use leakage-free connected-component splits and isolated artifacts")
    parser.add_argument("--finalists-from", default=None,
                        help="train only the best augedge architecture per track/view")
    parser.add_argument("--embedding-source", choices=EMBEDDING_SOURCES, default=None,
                        help="learned token IDs, or frozen bert_tiny WordPiece means")
    parser.add_argument("--use-edge-rel", action="store_true",
                        help="add a frozen dependency-label embedding aggregated at head tokens")
    parser.add_argument("--loss-type", choices=("bce", "focal"), default=None)
    parser.add_argument("--focal-gamma", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.strict_split:
        strict_root = enable_strict_mode(config)
        print(f"[config] strict leakage-free artifacts at {strict_root}")
    base_pooling = str(config["model"].get("pooling", "mean"))
    base_edge_attr = bool(config["model"].get("use_edge_attr", False))
    base_embedding = str(config["model"].get("embedding_source", "learned"))
    base_loss = str(config["training"].get("loss_type", "bce"))
    non_baseline = (
        (args.pooling is not None and args.pooling != base_pooling)
        or (args.use_edge_attr and not base_edge_attr)
        or (args.feature_mode is not None and args.feature_mode != "base")
        or (args.embedding_source is not None and args.embedding_source != base_embedding)
        or args.use_edge_rel
        or (args.loss_type is not None and args.loss_type != base_loss)
        or (args.label_smoothing is not None and args.label_smoothing > 0)
        or args.strict_split
    )
    if non_baseline and not args.variant:
        parser.error("--variant is required for any non-baseline experiment setting")

    variant = args.variant or "base"
    pooling = args.pooling or base_pooling
    use_edge_attr = args.use_edge_attr or base_edge_attr
    feature_mode = args.feature_mode or "base"
    embedding_source = args.embedding_source or base_embedding
    loss_type = args.loss_type or base_loss
    use_edge_rel = args.use_edge_rel or bool(config["model"].get("use_edge_rel", False))
    focal_gamma = (
        args.focal_gamma if args.focal_gamma is not None
        else float(config["training"].get("focal_gamma", 2.0))
    )
    label_smoothing = (
        args.label_smoothing if args.label_smoothing is not None
        else float(config["training"].get("label_smoothing", 0.0))
    )
    config["_runtime"] = {
        "variant": variant,
        "pooling": pooling,
        "use_edge_attr": use_edge_attr,
        "feature_mode": feature_mode,
        "embedding_source": embedding_source,
        "use_edge_rel": use_edge_rel,
        "loss_type": loss_type,
        "skip_existing": bool(args.skip_existing),
    }
    if args.finalists_from:
        config["_runtime"]["finalists"] = finalist_architectures(args.finalists_from)
        print(f"[config] finalists: {config['_runtime']['finalists']}")
    config["model"]["pooling"] = pooling
    config["model"]["use_edge_attr"] = use_edge_attr
    config["model"]["embedding_source"] = embedding_source
    config["model"]["use_edge_rel"] = use_edge_rel
    if embedding_source == "bert_tiny":
        config["model"]["embedding_dim"] = 128
    config["training"]["loss_type"] = loss_type
    config["training"]["focal_gamma"] = focal_gamma
    config["training"]["label_smoothing"] = label_smoothing
    if args.pilot_architectures:
        config["pilot"]["architectures"] = list(args.pilot_architectures)
    if use_edge_attr:
        print("[config] edge attributes: GAT consumes edge_dim, GCN consumes edge_weight; "
              "SAGE ignores them (augmented node features only).")
    if embedding_source == "bert_tiny":
        print("[config] frozen bert_tiny token embeddings (WordPiece means, cached)")
    if use_edge_rel:
        print("[config] dependency-label embeddings aggregated at head tokens")
    if loss_type == "focal" or label_smoothing:
        print(f"[config] loss={loss_type} gamma={focal_gamma} label_smoothing={label_smoothing}")

    for key in ("root", "checkpoints", "predictions", "logs", "figures", "metrics", "manifests"):
        Path(config["output"][key]).mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        for stage in ("build", "pilot", "train", "threshold", "evaluate", "report"):
            print(f"\n===== STAGE {stage} =====")
            STAGES[stage](config)
    else:
        STAGES[args.stage](config)


if __name__ == "__main__":
    main()
