"""Strict split context shared by every fusion experiment.

The outer split is the same strict connected-component split used by the
finalized GNN v1/v2 branches. Inner OOF folds are built *inside the outer
train rows only*, so fusion is fitted without ever seeing the outer validation
labels. The test partition remains empty in every manifest.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graph_model.tracks import (
    TRACK_ORDER,
    Cohort,
    build_all_cohorts,
    group_disjoint_split,
    k_fold_group_splits,
    load_config as load_v1_config,
    load_dataset,
)

from . import paths


def bootstrap() -> None:
    """Make the isolated v2 and fusion packages importable from the repo root."""
    for root in (str(paths.FUSION_ROOT), str(paths.V2_ROOT)):
        if root not in sys.path:
            sys.path.insert(0, root)


bootstrap()


@dataclass
class FusionContext:
    config_v1: dict[str, Any]
    config_v2: dict[str, Any]
    cohorts: dict[str, Cohort]
    outer: dict[str, dict[str, Any]]
    inner: dict[str, list[dict[str, Any]]]
    v1_finalists: dict[tuple[str, str], dict[str, Any]]
    v2_finalists: dict[str, dict[str, Any]]
    v2_train_kwargs: dict[str, Any]
    dataset_sha256: str


def _redirect_outputs(config: dict[str, Any], name: str) -> dict[str, Any]:
    """Point every writable config path into reports/fusion/generated."""
    root = paths.GENERATED / name
    config["output"]["root"] = str(root)
    for key in ("checkpoints", "predictions", "logs", "figures", "metrics", "manifests", "reports"):
        if key in config["output"]:
            config["output"][key] = str(root / Path(config["output"][key]).name)
    return config


def load_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    from gnn_v2.config import load_config as load_v2_config

    v1 = load_v1_config(paths.V1_CONFIG)
    strict_cfg = dict(v1["split"])
    strict_cfg["link_source_rows"] = True
    strict_cfg["link_near_duplicates"] = True
    v1["split"] = strict_cfg
    v1 = _redirect_outputs(v1, "v1")
    v1["graph"]["pt_root"] = str(paths.BUNDLES / "v1" / "pt")

    v2 = load_v2_config(paths.V2_CONFIG)
    v2 = _redirect_outputs(v2, "v2")
    v2["graph"]["bundle_root"] = str(paths.BUNDLES / "v2")
    # The frozen BERT context cache is copied into the isolated bundle root by
    # the prepare stage; v2's original cache file stays untouched.
    return v1, v2


def _subset_cohort(cohort: Cohort, ids: list[str]) -> Cohort:
    keep = set(ids)
    frame = cohort.frame[cohort.frame["sample_id"].isin(keep)].copy()
    if len(frame) != len(keep):
        raise ValueError(f"cohort subset for {cohort.spec.name} lost rows")
    return Cohort(spec=cohort.spec, frame=frame.reset_index(drop=True))


def v1_finalist_configs() -> dict[tuple[str, str], dict[str, Any]]:
    """Best strict GNN v1 run per (track, view), with its original settings."""
    results = json.loads(paths.V1_STRICT_RESULTS.read_text(encoding="utf-8"))
    best: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
    for record in results:
        if not record.get("metrics") or record.get("run_id", "").startswith("full_") is False:
            continue
        match = re.match(
            r"^full_([\w]+)_(task1|task2|task5|biscope_ai_only)_"
            r"(lexical|syntactic)_(gcn|sage|gat)_s\d+$",
            record["run_id"],
        )
        if not match:
            continue
        variant, track, view, architecture = match.groups()
        score = float(record["metrics"]["f1_macro"])
        key = (track, view)
        payload = {
            "run_id": record["run_id"],
            "variant": variant,
            "architecture": architecture,
            "f1_macro": score,
        }
        if key not in best or score > best[key][0]:
            best[key] = (score, payload)
    result = {key: value[1] for key, value in best.items()}
    if len(result) != 8:
        raise RuntimeError(f"expected 8 v1 finalists, found {len(result)}")
    return result


def v2_finalist_configs(config_v2: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reconstruct the finalized GNN v2 run settings from its recorded runs."""
    records = [
        json.loads(line)
        for line in paths.V2_RESULTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("run_id", "").startswith("GNN09")
    ]
    finalists: dict[str, dict[str, Any]] = {}
    for record in records:
        track = str(record["track"])
        view = str(record["view"])
        node = record["node_features"]
        if track not in finalists or str(record["seed"]) == "42":
            finalists[track] = finalists.get(track, {})
            finalists[track][view] = {
                "run_id": record["run_id"],
                "architecture": str(record["architecture"]),
                "pooling": str(record["pooling"]),
                "hidden_dim": int(record["hidden_dim"]),
                "layers": int(record["layers"]),
                "dropout": float(record["dropout"]),
                "residual": bool(record["residual"]),
                "layer_norm": bool(record["layer_norm"]),
                "graph_mod": str(record.get("graph_mod", "base")),
                "embedding_source": str(node.get("embedding_source", "bert_tiny")),
                "context_enabled": bool(node.get("context", False)),
                "pos_enabled": bool(node.get("pos", True)),
                "dep_rel": bool(node.get("dep_rel", False)),
                "position_bucket": bool(node.get("position_bucket", False)),
            }
    if len(finalists) != len(TRACK_ORDER):
        raise RuntimeError(f"expected v2 finalists for {len(TRACK_ORDER)} tracks, got {len(finalists)}")
    train_kwargs = dict(json.loads(paths.V2_OPTUNA.read_text(encoding="utf-8"))["params"])
    return finalists, train_kwargs


def load_context() -> FusionContext:
    paths.ensure_dirs()
    dataset_sha = paths.verify_dataset()
    v1, v2 = load_configs()
    frame = load_dataset(v2)
    cohorts = build_all_cohorts(v2, frame)

    if set(cohorts) != set(TRACK_ORDER):
        raise RuntimeError("unexpected track set")
    outer = {track: group_disjoint_split(cohorts[track], v2) for track in TRACK_ORDER}

    # Cross-check against the finalized strict v1 manifest (read-only).
    finalized = json.loads((paths.REPORT_ROOT.parent / "gnn" / "generated" / "strict" / "manifests" / "all_splits.json").read_text(encoding="utf-8"))
    for track in TRACK_ORDER:
        if sorted(finalized[track]["validation_ids"]) != outer[track]["validation_ids"]:
            raise RuntimeError(f"{track}: strict validation ids differ from finalized v1 manifest")
        if outer[track]["test_ids"]:
            raise RuntimeError(f"{track}: test partition is not empty")

    inner: dict[str, list[dict[str, Any]]] = {}
    for track in TRACK_ORDER:
        train_cohort = _subset_cohort(cohorts[track], outer[track]["train_ids"])
        folds = k_fold_group_splits(train_cohort, v2, n_splits=3)
        val_union = {sample_id for fold in folds for sample_id in fold["validation_ids"]}
        if val_union != set(outer[track]["train_ids"]):
            raise RuntimeError(f"{track}: inner folds do not cover the outer train exactly")
        for index, fold in enumerate(folds):
            if set(fold["train_ids"]) & set(fold["validation_ids"]):
                raise RuntimeError(f"{track}: inner fold {index} is not group-disjoint")
            if set(fold["validation_ids"]) & set(outer[track]["validation_ids"]):
                raise RuntimeError(f"{track}: inner fold leaks outer validation")
        inner[track] = folds

    manifest = {
        "dataset_sha256": dataset_sha,
        "method": v2["split"]["method"],
        "link_source_rows": True,
        "link_near_duplicates": True,
        "near_duplicate_threshold": v2["split"]["near_duplicate_threshold"],
        "n_inner_folds": 3,
        "tracks": {
            track: {
                "cohort_size": len(cohorts[track].frame),
                "class_counts": cohorts[track].class_counts(),
                "outer_train_ids": outer[track]["train_ids"],
                "outer_validation_ids": outer[track]["validation_ids"],
                "outer_test_ids": [],
                "inner_folds": [
                    {
                        "fold": fold["fold"],
                        "train_ids": fold["train_ids"],
                        "validation_ids": fold["validation_ids"],
                        "train_class_counts": fold["train_class_counts"],
                        "validation_class_counts": fold["validation_class_counts"],
                    }
                    for fold in inner[track]
                ],
            }
            for track in TRACK_ORDER
        },
    }
    (paths.SPLITS / "fusion_splits.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    v1_finalists = v1_finalist_configs()
    v2_finalists, v2_train_kwargs = v2_finalist_configs(v2)
    return FusionContext(
        config_v1=v1,
        config_v2=v2,
        cohorts=cohorts,
        outer=outer,
        inner=inner,
        v1_finalists=v1_finalists,
        v2_finalists=v2_finalists,
        v2_train_kwargs=v2_train_kwargs,
        dataset_sha256=dataset_sha,
    )


def split_ids(ctx: FusionContext, track: str, split_tag: str) -> tuple[list[str], list[str]]:
    """Return (train_ids, predict_ids) for an outer or inner split tag."""
    if split_tag == "outer":
        return ctx.outer[track]["train_ids"], ctx.outer[track]["validation_ids"]
    if split_tag.startswith("fold"):
        index = int(split_tag.replace("fold", ""))
        fold = ctx.inner[track][index]
        return fold["train_ids"], fold["validation_ids"]
    raise ValueError(f"unknown split tag {split_tag!r}")
