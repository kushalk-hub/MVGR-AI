"""Strict, train-only refits of the finalized deterministic XGBoost model.

The shipped ``models/deterministic/best_model.pkl`` was trained on a different
split, so scoring it on the GNN strict validation rows would be contaminated.
This module refits the documented XGBoost specification and its train-only
feature selection/preprocessing on each strict fold-train partition. The frozen
model artifact is only read, never written.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from detection.feature_alignment import (
    feature_columns,
    load_fused_features,
    select_features_train_only,
)
from detection.predictor import DeterministicDetector
from detection.preprocessing import fit_preprocessor
from detection.train_models import fit_final, model_specs, positive_probability

from . import context, io, paths


def load_features() -> Any:
    frame = load_fused_features(paths.FEATURE_MATRIX)
    frame["sample_id"] = frame["sample_id"].astype(str)
    return frame[[ "sample_id", *feature_columns(frame) ]].copy()


def strict_params() -> dict[str, Any]:
    payload = paths.DETERMINISTIC_PARAMS.read_text(encoding="utf-8")
    import json

    return json.loads(payload)


def fit_and_predict(
    train_ids: list[str],
    predict_ids: list[str],
    labels: dict[str, int],
    *,
    tag: str,
    track: str,
) -> dict[str, Any]:
    """Refit feature selection, preprocessing and XGBoost on train_ids only."""
    prediction_file = io.prediction_path("deterministic", track, tag)
    fit_report = paths.METRICS / f"deterministic_{track}_{tag}_fit.json"
    if prediction_file.exists() and fit_report.exists():
        return {"prediction_file": str(prediction_file), "n_train": None, "cached": True}
    frame = load_features()
    train_frame = frame[frame["sample_id"].isin(set(train_ids))].copy()
    predict_frame = frame[frame["sample_id"].isin(set(predict_ids))].copy()
    if len(train_frame) != len(set(train_ids)) or len(predict_frame) != len(set(predict_ids)):
        raise ValueError(f"{track}/{tag}: feature matrix does not cover the split")

    selected, selection_report = select_features_train_only(train_frame)
    train_frame = train_frame[["sample_id", *selected]]
    predict_frame = predict_frame[["sample_id", *selected]]
    preprocessor = fit_preprocessor(train_frame, selected)
    x_train = preprocessor.transform(train_frame)
    x_predict = preprocessor.transform(predict_frame)
    y_train = np.asarray([int(labels[sample_id]) for sample_id in train_frame["sample_id"]], dtype=int)

    spec = model_specs()["xgboost"]
    estimator = fit_final(spec, x_train, y_train, strict_params())
    probabilities = positive_probability(estimator, x_predict)

    prediction_file = io.write_predictions(
        io.prediction_path("deterministic", track, tag),
        predict_frame["sample_id"].tolist(),
        probabilities.tolist(),
    )
    io.write_json(
        paths.METRICS / f"deterministic_{track}_{tag}_fit.json",
        {
            "track": track,
            "split": tag,
            "n_train": int(len(train_frame)),
            "n_predict": int(len(predict_frame)),
            "feature_selection": selection_report,
            "preprocessor": preprocessor.to_dict(),
            "estimator": spec.name,
            "params": strict_params(),
            "prediction_file": str(prediction_file.relative_to(paths.REPO_ROOT)),
        },
    )
    return {"prediction_file": str(prediction_file), "n_train": len(train_frame)}


def generate(ctx: context.FusionContext, split_tags: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for track in context.TRACK_ORDER:
        labels = ctx.cohorts[track].labels
        for tag in split_tags:
            train_ids, predict_ids = context.split_ids(ctx, track, tag)
            result[f"{track}|{tag}"] = fit_and_predict(
                train_ids, predict_ids, labels, tag=tag, track=track
            )
    io.save_metrics("deterministic_oof_manifest.json", result)
    return result


def shipped_predictions(ctx: context.FusionContext) -> dict[str, Any]:
    """Score the frozen finalized model; reported only as a contaminated reference."""
    detector = DeterministicDetector.load(paths.REPO_ROOT / "models" / "deterministic" / "best_model.pkl")
    frame = load_fused_features(paths.FEATURE_MATRIX)
    frame["sample_id"] = frame["sample_id"].astype(str)
    result: dict[str, Any] = {}
    for track in context.TRACK_ORDER:
        _, predict_ids = context.split_ids(ctx, track, "outer")
        target = paths.PREDICTIONS / f"deterministic_shipped_{track}_outer_s42.jsonl"
        if target.exists():
            result[track] = str(target)
            continue
        subset = frame[frame["sample_id"].isin(set(predict_ids))].copy()
        predictions = detector.predict_batch(subset.reindex(columns=detector.feature_names))
        by_id = {
            str(sample_id): float(item["ai_probability"])
            for sample_id, item in zip(subset["sample_id"], predictions)
        }
        probabilities = [by_id[str(sample_id)] for sample_id in predict_ids]
        path = io.write_predictions(
            paths.PREDICTIONS / f"deterministic_shipped_{track}_outer_s42.jsonl",
            predict_ids,
            probabilities,
        )
        result[track] = str(path)
    io.save_metrics("deterministic_shipped_reference.json", result)
    return result
