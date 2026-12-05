"""Strict refits of the finalized GNN v1 and GNN v2 configurations.

Every split gets its own label-free graph bundle with vocabularies fitted on
that split's train rows only. Checkpoints, histories and predictions are written
under ``reports/fusion/generated/``; the finalized v1/v2 artifacts are read only.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

from graph_model.datasets.graph_loader import make_loader, prepare_track_view
from graph_model.graph_construction import persistence
from graph_model.models.embeddings import embedding_matrix, vocabulary_tokens
from graph_model.training.trainer import train_model

from . import context, io, paths


def v2_model_kwargs(finalist: dict[str, Any]) -> dict[str, Any]:
    """Translate recorded V2 node-feature flags into constructor keyword names."""
    return {
        "architecture": str(finalist["architecture"]),
        "pooling": str(finalist["pooling"]),
        "hidden_dim": int(finalist["hidden_dim"]),
        "layers": int(finalist["layers"]),
        "dropout": float(finalist["dropout"]),
        "residual": bool(finalist["residual"]),
        "layer_norm": bool(finalist["layer_norm"]),
        "embedding_source": str(finalist["embedding_source"]),
        "context_enabled": bool(finalist["context_enabled"]),
        "pos_enabled": bool(finalist["pos_enabled"]),
        "rel_enabled": bool(finalist["dep_rel"]),
        "position_enabled": bool(finalist["position_bucket"]),
        "sage_aggregator": "mean",
    }


V1_VARIANTS: dict[str, dict[str, Any]] = {
    "full_embbert": {
        "embedding_source": "bert_tiny", "embedding_dim": 128,
        "use_edge_attr": True, "use_edge_rel": False,
        "loss_type": "bce", "label_smoothing": 0.0, "feature_mode": "aug",
    },
    "full_focal": {
        "embedding_source": "learned", "embedding_dim": 32,
        "use_edge_attr": True, "use_edge_rel": False,
        "loss_type": "focal", "label_smoothing": 0.05, "feature_mode": "aug",
    },
    "full_augedge": {
        "embedding_source": "learned", "embedding_dim": 32,
        "use_edge_attr": True, "use_edge_rel": False,
        "loss_type": "bce", "label_smoothing": 0.0, "feature_mode": "aug",
    },
    "full_edgerel": {
        "embedding_source": "learned", "embedding_dim": 32,
        "use_edge_attr": True, "use_edge_rel": True,
        "loss_type": "bce", "label_smoothing": 0.0, "feature_mode": "aug",
    },
    "full_strictaugedge": {
        "embedding_source": "learned", "embedding_dim": 32,
        "use_edge_attr": True, "use_edge_rel": False,
        "loss_type": "bce", "label_smoothing": 0.0, "feature_mode": "aug",
    },
}


def _tag_config(base: dict[str, Any], tag: str, family: str) -> dict[str, Any]:
    config = copy.deepcopy(base)
    root = paths.GENERATED / family / tag
    config["output"]["root"] = str(root)
    for key in ("checkpoints", "predictions", "logs", "figures", "metrics", "manifests"):
        config["output"][key] = str(root / Path(config["output"][key]).name)
    return config


def _class_counts(labels: dict[str, int], ids: list[str]) -> dict[str, int]:
    return {
        "0": sum(int(labels[sample_id]) == 0 for sample_id in ids),
        "1": sum(int(labels[sample_id]) == 1 for sample_id in ids),
    }


def _copy_embedding_cache(config: dict[str, Any]) -> None:
    """Copy the frozen strict BERT cache into the isolated v1 output tree."""
    source = paths.REPORT_ROOT.parent / "gnn" / "generated" / "strict" / "embeddings"
    if not source.exists():
        return
    target = Path(config["output"]["root"]) / "embeddings"
    target.mkdir(parents=True, exist_ok=True)
    for cache_file in source.glob("bert_tiny_*.npy"):
        if not (target / cache_file.name).exists():
            shutil.copyfile(cache_file, target / cache_file.name)


# --------------------------------------------------------------------------- #
# GNN v1
# --------------------------------------------------------------------------- #
def train_v1(
    ctx: context.FusionContext, track: str, split_tag: str, seed: int
) -> dict[str, Any]:
    meta_path = paths.METRICS / f"gnn_v1_{track}_{split_tag}_s{seed}.json"
    if meta_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if all(Path(view["prediction_file"]).exists() for view in cached["views"].values()):
            return cached["views"]
    train_ids, predict_ids = context.split_ids(ctx, track, split_tag)
    cohort = ctx.cohorts[track]
    labels = cohort.labels
    config = _tag_config(ctx.config_v1, split_tag, "v1")
    config["graph"]["pt_root"] = str(paths.BUNDLES / "v1" / split_tag / "pt")
    _copy_embedding_cache(config)

    build_report = json.loads(paths.V1_STRICT_BUILD_REPORT.read_text(encoding="utf-8"))
    prepared: dict[str, Any] = {}
    for view in config["graph"]["views"]:
        prepared[view] = prepare_track_view(
            config=config,
            build_report=build_report,
            track=track,
            view=view,
            train_ids=train_ids,
            all_ids=cohort.sample_ids,
            labels=labels,
            feature_mode="aug",
        )

    outputs: dict[str, Any] = {}
    for view in config["graph"]["views"]:
        finalist = ctx.v1_finalists[(track, view)]
        variant = str(finalist["variant"])
        if not variant.startswith("full_"):
            variant = f"full_{variant}"
        if variant not in V1_VARIANTS:
            raise RuntimeError(f"unsupported v1 finalist variant {variant!r}")
        settings = V1_VARIANTS[variant]
        config["model"]["embedding_source"] = settings["embedding_source"]
        config["model"]["embedding_dim"] = int(settings["embedding_dim"])
        config["model"]["use_edge_attr"] = bool(settings["use_edge_attr"])
        config["model"]["use_edge_rel"] = bool(settings["use_edge_rel"])
        config["model"]["loss_type"] = settings["loss_type"]
        config["training"]["label_smoothing"] = float(settings["label_smoothing"])
        config["model"]["pooling"] = "mean"

        bundle_path = persistence.artifact_path(config, track, view, feature_mode="aug")
        bundle = persistence.load_graph_bundle(bundle_path)
        train_loader = make_loader(
            bundle, train_ids, labels,
            batch_size=int(config["training"]["batch_size"]),
            shuffle=True, num_workers=int(config["execution"].get("num_workers", 0)),
        )
        val_loader = make_loader(
            bundle, predict_ids, labels,
            batch_size=int(config["training"]["batch_size"]),
            shuffle=False, num_workers=int(config["execution"].get("num_workers", 0)),
        )
        vocab_path = Path(config["output"]["root"]) / "vocabularies" / f"{track}_{view}_vocab_aug.json"
        pretrained = None
        if settings["embedding_source"] != "learned":
            pretrained = embedding_matrix(
                tokens=vocabulary_tokens(vocab_path),
                embedding_dim=int(settings["embedding_dim"]),
                source=settings["embedding_source"],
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
            "architecture": str(finalist["architecture"]),
            "track": track,
            "view": view,
            "feature_mode": "aug",
            "vocabulary_size": int(bundle["vocabulary_size"]),
            "vocabulary_sha256": str(bundle["vocabulary_sha256"]),
            "graph_build_id": str(bundle["graph_build_id"]),
            "numeric_feature_count": len(bundle["numeric_features"]),
            "pos_vocab_size": int(bundle.get("pos_vocab_size", 1)),
            "pretrained_embeddings": pretrained,
            "rel_vocab_size": rel_vocab_size,
        }
        run_id = f"fusion_v1_{track}_{view}_{split_tag}_s{seed}"
        result = train_model(
            config=config,
            model_kwargs=model_kwargs,
            train_loader=train_loader,
            val_loader=val_loader,
            run_id=run_id,
            class_names=list(cohort.spec.class_names),
            train_class_counts=_class_counts(labels, train_ids),
            seed=seed,
        )
        path = io.write_predictions(
            io.prediction_path(f"gnn_v1_{view}", track, split_tag, seed),
            result["best_sample_ids"], result["best_probabilities"],
        )
        outputs[view] = {
            "prediction_file": str(path),
            "variant": variant,
            "architecture": str(finalist["architecture"]),
            "best_epoch": int(result["best_epoch"]),
            "training_seconds": float(result["duration_seconds"]),
            "finalist_run_id": finalist["run_id"],
        }
    io.write_json(
        paths.METRICS / f"gnn_v1_{track}_{split_tag}_s{seed}.json",
        {
            "track": track, "split": split_tag, "seed": seed,
            "n_train": len(train_ids), "n_predict": len(predict_ids),
            "prepared": {
                key: {k: value[k] for k in ("vocabulary_size", "vocabulary_sha256", "graphs_built")}
                for key, value in prepared.items()
            },
            "views": outputs,
        },
    )
    return outputs


def generate_v1(ctx: context.FusionContext, split_tags: list[str], seeds: list[int]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for seed in seeds:
        for track in context.TRACK_ORDER:
            for tag in split_tags:
                result[f"{track}|{tag}|{seed}"] = train_v1(ctx, track, tag, seed)
    io.save_metrics("gnn_v1_oof_manifest.json", result)
    return result


# --------------------------------------------------------------------------- #
# GNN v2
# --------------------------------------------------------------------------- #
def _prepare_v2(ctx: context.FusionContext, track: str, split_tag: str) -> dict[str, Any]:
    from gnn_v2.data import prepare_bundles

    root = paths.BUNDLES / "v2" / split_tag
    manifest = paths.GENERATED / "v2" / split_tag / "manifests" / "v2_preparation.json"
    bundles_ready = all(
        (root / "base" / track / f"{view}.pt").exists()
        for view in ("lexical", "syntactic")
    )
    if bundles_ready and manifest.exists():
        return json.loads(manifest.read_text(encoding="utf-8"))

    config = _tag_config(ctx.config_v2, split_tag, "v2")
    config["graph"]["bundle_root"] = str(paths.BUNDLES / "v2" / split_tag)
    config["output"]["manifests"] = str(paths.GENERATED / "v2" / split_tag / "manifests")
    cache_source = paths.V2_CONTEXT_CACHE
    cache_target = Path(config["graph"]["bundle_root"]) / "bert_context_global.pt"
    if cache_source.exists() and not cache_target.exists():
        cache_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache_source, cache_target)
    single = copy.deepcopy(config)
    single["tracks"] = {track: ctx.config_v2["tracks"][track]}
    return prepare_bundles(single, graph_mods=("base",), with_context=True)


def train_v2(
    ctx: context.FusionContext, track: str, split_tag: str, seed: int
) -> dict[str, Any]:
    meta_path = paths.METRICS / f"gnn_v2_{track}_{split_tag}_s{seed}.json"
    if meta_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if all(Path(view["prediction_file"]).exists() for view in cached["views"].values()):
            return cached["views"]
    from gnn_v2.data import bundle_path, load_bundle
    from gnn_v2.trainer import train_model_v2

    train_ids, predict_ids = context.split_ids(ctx, track, split_tag)
    cohort = ctx.cohorts[track]
    labels = cohort.labels
    report = _prepare_v2(ctx, track, split_tag)
    config = _tag_config(ctx.config_v2, split_tag, "v2")
    config["graph"]["bundle_root"] = str(paths.BUNDLES / "v2" / split_tag)

    split = {
        "train_ids": train_ids,
        "validation_ids": predict_ids,
        "train_class_counts": _class_counts(labels, train_ids),
        "validation_class_counts": _class_counts(labels, predict_ids),
    }
    outputs: dict[str, Any] = {}
    for view in config["graph"]["views"]:
        finalist = ctx.v2_finalists[track][view]
        kwargs = v2_model_kwargs(finalist)
        bundle = load_bundle(bundle_path(config, track, view, finalist["graph_mod"]))
        run_id = f"fusion_v2_{track}_{view}_{split_tag}_s{seed}"
        record = train_model_v2(
            config=config,
            bundle=bundle,
            cohort=cohort,
            split=split,
            run_id=run_id,
            seed=seed,
            model_kwargs=kwargs,
            train_kwargs=ctx.v2_train_kwargs,
            persist=True,
        )
        source = Path(record["prediction_path"])
        if not source.exists():
            source = paths.REPO_ROOT / source
        table = io.read_predictions(source)
        predicted_ids = list(table)
        probabilities = list(table.values())
        path = io.write_predictions(
            io.prediction_path(f"gnn_v2_{view}", track, split_tag, seed),
            predicted_ids, probabilities,
        )
        outputs[view] = {
            "prediction_file": str(path),
            "architecture": kwargs["architecture"],
            "pooling": kwargs["pooling"],
            "best_epoch": int(record["best_epoch"]),
            "training_seconds": float(record["training_seconds"]),
            "finalist_run_id": finalist["run_id"],
        }
    io.write_json(
        paths.METRICS / f"gnn_v2_{track}_{split_tag}_s{seed}.json",
        {
            "track": track, "split": split_tag, "seed": seed,
            "n_train": len(train_ids), "n_predict": len(predict_ids),
            "graph_preparation": {
                key: {k: value[k] for k in ("n_graphs", "mean_nodes", "mean_edges")}
                for key, value in report.items()
            },
            "views": outputs,
        },
    )
    return outputs


def generate_v2(ctx: context.FusionContext, split_tags: list[str], seeds: list[int]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for seed in seeds:
        for track in context.TRACK_ORDER:
            for tag in split_tags:
                result[f"{track}|{tag}|{seed}"] = train_v2(ctx, track, tag, seed)
    io.save_metrics("gnn_v2_oof_manifest.json", result)
    return result
