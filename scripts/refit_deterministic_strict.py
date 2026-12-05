#!/usr/bin/env python
"""Phase 2: authorized strict-split deterministic refit and deployment bundle.

This is the one training run the readiness audit required. It refits the
documented XGBoost estimator and its train-only feature selection /
preprocessing on the **strict outer train rows only** and persists a reusable
``DetectorBundle`` under ``models/deployment/deterministic/<task>/``.

Guardrails
----------
* Only strict ``outer_train_ids`` are used for selection, preprocessing and
  fitting. Validation rows are used solely to verify the refit against the
  saved strict predictions; they never touch the fit.
* The exact recorded feature order is reproduced and asserted. A mismatch
  stops the run before anything is written.
* The six tuned XGBoost parameters, ``random_state=42`` and the original
  branch defaults are reused unchanged.
* Nothing is overwritten unless ``--force`` is passed. Existing checkpoints,
  the strict split, datasets and validation reports are never modified.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.inference.artifacts import (  # noqa: E402
    DETERMINISTIC_DEPLOYMENT,
    FUSION_SPLITS,
    METRICS,
    PREDICTIONS,
    TASKS,
    sha256_file,
    sha256_json,
    split_hash,
    verify_dataset,
)
from detection.feature_alignment import (  # noqa: E402
    feature_columns,
    load_fused_features,
    select_features_train_only,
)
from detection.predictor import DetectorBundle, save_bundle  # noqa: E402
from detection.preprocessing import fit_preprocessor  # noqa: E402
from detection.train_models import fit_final, model_specs, positive_probability  # noqa: E402
from graph_model.tracks import (  # noqa: E402
    build_all_cohorts,
    load_config as load_v1_config,
    load_dataset,
)

CLASS_NAMES: dict[str, tuple[str, str]] = {
    "task1": ("human_produced_paraphrase", "llm_produced_paraphrase"),
    "task2": ("human_original", "ai_generated"),
    "task5": ("human_original", "deep_ai_paraphrase"),
    "biscope_ai_only": ("ai_original", "ai_paraphrased"),
}

TOLERANCE_EXACT = 1e-6
TOLERANCE_EQUIVALENT = 1e-3


def _library_versions() -> dict[str, str]:
    import pandas
    import scipy
    import sklearn
    import xgboost

    return {
        "python": sys.version.split()[0],
        "xgboost": xgboost.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
    }


def _strict_params() -> dict[str, Any]:
    from backend.inference.artifacts import XGBOOST_BEST_PARAMS

    return json.loads(XGBOOST_BEST_PARAMS.read_text(encoding="utf-8"))


def _load_labels() -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    """Build cohorts read-only and return per-task labels plus verification info."""
    config = load_v1_config("configs/gnn_config.yaml")
    frame = load_dataset(config)
    cohorts = build_all_cohorts(config, frame)
    manifest = json.loads(FUSION_SPLITS.read_text(encoding="utf-8"))
    labels: dict[str, dict[str, int]] = {}
    checks: dict[str, Any] = {}
    for task in TASKS:
        record = manifest["tracks"][task]
        train_ids = set(record["outer_train_ids"])
        val_ids = set(record["outer_validation_ids"])
        cohort_ids = set(cohorts[task].sample_ids)
        if train_ids & val_ids:
            raise RuntimeError(f"{task}: strict train/validation overlap")
        if not (train_ids | val_ids) <= cohort_ids:
            raise RuntimeError(f"{task}: split ids missing from cohort")
        if (train_ids | val_ids) != cohort_ids:
            raise RuntimeError(f"{task}: split + test do not cover the cohort")
        labels[task] = cohorts[task].labels
        checks[task] = {
            "cohort_size": len(cohort_ids),
            "train_rows": len(train_ids),
            "validation_rows": len(val_ids),
            "train_validation_overlap": len(train_ids & val_ids),
            "test_rows": len(record.get("outer_test_ids", [])),
        }
    return labels, checks


def _saved_predictions(task: str) -> dict[str, float]:
    path = PREDICTIONS / f"deterministic_{task}_outer_s42.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing strict validation reference: {path}")
    result: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            result[str(row["sample_id"])] = float(row["probability"])
    return result


def refit_task(
    task: str,
    *,
    frame: Any,
    labels: dict[str, int],
    train_ids: list[str],
    val_ids: list[str],
    force: bool,
) -> dict[str, Any]:
    task_dir = DETERMINISTIC_DEPLOYMENT / task
    bundle_path = task_dir / "bundle.pkl"
    manifest_path = task_dir / "manifest.json"
    if bundle_path.exists() and not force:
        print(f"  [{task}] bundle exists, skipping fit (use --force to refit)")
        return {"task": task, "skipped": True, "bundle": str(bundle_path)}

    recorded = json.loads(
        (METRICS / f"deterministic_{task}_outer_fit.json").read_text(encoding="utf-8")
    )
    recorded_features: list[str] = recorded["preprocessor"]["feature_names"]
    recorded_dropped: list[str] = recorded["preprocessor"]["dropped_columns"]

    train_frame = frame[frame["sample_id"].isin(set(train_ids))].copy()
    val_frame = frame[frame["sample_id"].isin(set(val_ids))].copy()
    if len(train_frame) != len(set(train_ids)) or len(val_frame) != len(set(val_ids)):
        raise RuntimeError(f"{task}: feature matrix does not cover the split")
    if len(train_frame) != recorded["n_train"] or len(val_frame) != recorded["n_predict"]:
        raise RuntimeError(
            f"{task}: row counts {len(train_frame)}/{len(val_frame)} do not match "
            f"the recorded {recorded['n_train']}/{recorded['n_predict']}"
        )

    selected, selection_report = select_features_train_only(train_frame)
    if selected != recorded_features:
        only_new = sorted(set(selected) - set(recorded_features))[:5]
        only_rec = sorted(set(recorded_features) - set(selected))[:5]
        raise RuntimeError(
            f"{task}: train-only feature selection does not reproduce the recorded "
            f"order (new={only_new}, missing={only_rec}). Refusing to fit."
        )
    if selection_report.get("dropped_constant") != recorded["feature_selection"].get(
        "dropped_constant"
    ):
        raise RuntimeError(f"{task}: dropped_constant differs from the recorded fit")
    if selection_report.get("dropped_correlated") != recorded["feature_selection"].get(
        "dropped_correlated"
    ):
        raise RuntimeError(f"{task}: dropped_correlated differs from the recorded fit")

    train_frame = train_frame[["sample_id", *selected]]
    val_frame = val_frame[["sample_id", *selected]]

    preprocessor = fit_preprocessor(train_frame, selected)
    if list(preprocessor.dropped_columns) != recorded_dropped:
        raise RuntimeError(f"{task}: preprocessor dropped columns differ")
    x_train = preprocessor.transform(train_frame)
    x_val = preprocessor.transform(val_frame)
    y_train = np.asarray(
        [int(labels[sample_id]) for sample_id in train_frame["sample_id"]], dtype=int
    )

    params = _strict_params()
    spec = model_specs()["xgboost"]
    estimator = fit_final(spec, x_train, y_train, params)
    probabilities = positive_probability(estimator, x_val)

    saved = _saved_predictions(task)
    compared_ids = [str(sample_id) for sample_id in val_frame["sample_id"]]
    if set(compared_ids) != set(saved):
        raise RuntimeError(f"{task}: refit validation ids differ from the saved file")
    got = {sample_id: float(probability) for sample_id, probability in zip(compared_ids, probabilities)}
    differences = np.asarray([abs(got[sid] - saved[sid]) for sid in compared_ids])
    max_abs_diff = float(differences.max()) if len(differences) else 0.0
    mean_abs_diff = float(differences.mean()) if len(differences) else 0.0
    refit_labels = (probabilities >= 0.5).astype(int)
    saved_labels = np.asarray([1 if saved[sid] >= 0.5 else 0 for sid in compared_ids])
    label_agreement = float((refit_labels == saved_labels).mean())

    if max_abs_diff <= TOLERANCE_EXACT:
        status = "exact"
    elif max_abs_diff <= TOLERANCE_EQUIVALENT and label_agreement == 1.0:
        status = "functionally_equivalent"
    else:
        raise RuntimeError(
            f"{task}: refit does not reproduce the strict validation predictions "
            f"(max_abs_diff={max_abs_diff:.3e}, label_agreement={label_agreement:.4f}). "
            "Refusing to persist an unverified estimator."
        )

    metadata = {
        "task": task,
        "estimator": spec.name,
        "model_label": spec.label,
        "feature_names": selected,
        "dropped_columns": preprocessor.dropped_columns,
        "constant_columns": preprocessor.constant_columns,
        "class_names": list(CLASS_NAMES[task]),
        "positive_class_index": 1,
        "positive_class_name": CLASS_NAMES[task][1],
        "n_train": int(len(train_frame)),
        "n_validation": int(len(val_frame)),
        "feature_selection": selection_report,
        "xgboost_params": params,
        "random_state": 42,
        "n_jobs": -1,
        "cpu_count": os.cpu_count(),
        "library_versions": _library_versions(),
        "split_sha256": split_hash(task),
        "strict_validation_reference": str(
            (PREDICTIONS / f"deterministic_{task}_outer_s42.jsonl").relative_to(
                Path(__file__).resolve().parents[1]
            )
        ),
        "verification": {
            "status": status,
            "n_compared": len(compared_ids),
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "label_agreement": label_agreement,
        },
    }
    bundle = DetectorBundle(
        estimator=estimator,
        preprocessor=preprocessor,
        feature_names=selected,
        model_name=spec.name,
        model_label=spec.label,
        metadata=metadata,
    )

    task_dir.mkdir(parents=True, exist_ok=True)
    save_bundle(bundle, bundle_path)

    preprocessing_payload = {
        "feature_names": selected,
        "dropped_columns": preprocessor.dropped_columns,
        "constant_columns": preprocessor.constant_columns,
        "median_values": [float(v) for v in preprocessor.median_values],
        "mean_values": [float(v) for v in preprocessor.mean_values],
        "scale_values": [float(v) for v in preprocessor.scale_values],
        "scaled": bool(preprocessor.scaled),
        "fitted": bool(preprocessor.fitted),
    }
    preprocessing_path = task_dir / "preprocessing.json"
    preprocessing_path.write_text(
        json.dumps(preprocessing_payload, indent=2) + "\n", encoding="utf-8"
    )

    validation_path = task_dir / "validation_predictions.jsonl"
    with validation_path.open("w", encoding="utf-8") as handle:
        for sample_id in compared_ids:
            handle.write(
                json.dumps({"sample_id": sample_id, "probability": got[sample_id]}) + "\n"
            )

    manifest = dict(metadata)
    manifest.update(
        {
            "bundle_path": bundle_path.relative_to(Path(__file__).resolve().parents[1]).as_posix(),
            "bundle_sha256": sha256_file(bundle_path),
            "preprocessing_path": preprocessing_path.relative_to(
                Path(__file__).resolve().parents[1]
            ).as_posix(),
            "preprocessing_sha256": sha256_file(preprocessing_path),
            "validation_predictions_path": validation_path.relative_to(
                Path(__file__).resolve().parents[1]
            ).as_posix(),
            "validation_predictions_sha256": sha256_file(validation_path),
        }
    )
    manifest["manifest_payload_sha256"] = sha256_json(
        {k: v for k, v in manifest.items() if k != "manifest_payload_sha256"}
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(
        f"  [{task}] {status}: n_train={len(train_frame)} n_val={len(val_frame)} "
        f"features={len(selected)} max_abs_diff={max_abs_diff:.3e} "
        f"label_agreement={label_agreement:.4f}"
    )
    return {
        "task": task,
        "skipped": False,
        "status": status,
        "max_abs_diff": max_abs_diff,
        "label_agreement": label_agreement,
        "bundle_sha256": manifest["bundle_sha256"],
        "bundle": str(bundle_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing deployment bundle (never touches protected artifacts)",
    )
    args = parser.parse_args(argv)

    verify_dataset()
    print("dataset sha256 verified")

    labels, checks = _load_labels()
    print("strict split integrity verified:")
    for task, check in checks.items():
        print(
            f"  {task}: train={check['train_rows']} val={check['validation_rows']} "
            f"test={check['test_rows']} overlap={check['train_validation_overlap']}"
        )

    frame = load_fused_features(
        Path(__file__).resolve().parents[1]
        / "data/processed/fingerprinting_10k/fused_multiview_features.csv"
    )
    frame["sample_id"] = frame["sample_id"].astype(str)
    frame = frame[["sample_id", *feature_columns(frame)]].copy()

    manifest = json.loads(FUSION_SPLITS.read_text(encoding="utf-8"))
    results = []
    for task in TASKS:
        record = manifest["tracks"][task]
        results.append(
            refit_task(
                task,
                frame=frame,
                labels=labels[task],
                train_ids=list(record["outer_train_ids"]),
                val_ids=list(record["outer_validation_ids"]),
                force=args.force,
            )
        )

    report = {
        "dataset_sha256": verify_dataset(),
        "split_checks": checks,
        "tolerance_exact": TOLERANCE_EXACT,
        "tolerance_equivalent": TOLERANCE_EQUIVALENT,
        "results": results,
    }
    report_path = DETERMINISTIC_DEPLOYMENT / "refit_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"refit report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
