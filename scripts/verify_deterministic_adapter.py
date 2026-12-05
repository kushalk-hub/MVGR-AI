#!/usr/bin/env python
"""Verify the raw-text deterministic adapter against saved strict validation.

Read-only: it never writes a model or validation artifact. For each requested
task it takes the first ``--limit`` saved strict validation sample ids, reads
their raw text from ``10000.csv``, runs the production adapter, and reports the
absolute probability difference against the saved strict prediction.

A separate optional check re-extracts the features and compares them with the
precomputed offline feature matrix, so any raw-text vs offline extraction gap
is visible rather than hidden.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.inference.artifacts import FEATURE_MATRIX, PREDICTIONS, TASKS  # noqa: E402
from backend.inference.deterministic import DeterministicAdapter  # noqa: E402
from backend.inference.features import extract_document_features  # noqa: E402


def saved_predictions(task: str) -> dict[str, float]:
    path = PREDICTIONS / f"deterministic_{task}_outer_s42.jsonl"
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row["sample_id"])] = float(row["probability"])
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument(
        "--compare-features",
        action="store_true",
        help="also compare raw-text features with the precomputed offline matrix",
    )
    args = parser.parse_args(argv)

    dataset = pd.read_csv(REPO_ROOT / "10000.csv", usecols=["sample_id", "text"])
    dataset["sample_id"] = dataset["sample_id"].astype(str)
    texts = dict(zip(dataset["sample_id"], dataset["text"]))

    matrix = None
    if args.compare_features:
        matrix = pd.read_csv(FEATURE_MATRIX)
        matrix["sample_id"] = matrix["sample_id"].astype(str)

    failures = 0
    summary = {}
    for task in args.tasks:
        adapter = DeterministicAdapter(task)
        saved = saved_predictions(task)
        chosen = list(saved)[: args.limit]
        differences = []
        feature_differences = []
        for sample_id in chosen:
            text = texts[sample_id]
            prediction = adapter.predict(text)
            difference = abs(prediction.probability - saved[sample_id])
            differences.append(difference)
            print(
                f"[{task}] {sample_id}: adapter={prediction.probability:.8f} "
                f"saved={saved[sample_id]:.8f} |diff|={difference:.3e}"
            )
            if matrix is not None:
                row = matrix[matrix["sample_id"] == sample_id]
                if len(row) == 1:
                    raw = extract_document_features(
                        text,
                        feature_names=adapter.feature_names,
                    )
                    offline = row.iloc[0]
                    per_feature = []
                    nan_mismatches = []
                    for name in adapter.feature_names:
                        offline_value = float(offline[name])
                        raw_value = float(raw[name])
                        offline_nan = np.isnan(offline_value)
                        raw_nan = np.isnan(raw_value)
                        if offline_nan and raw_nan:
                            continue
                        if offline_nan != raw_nan:
                            nan_mismatches.append(name)
                            continue
                        per_feature.append(abs(raw_value - offline_value))
                    if nan_mismatches:
                        print(
                            f"    NaN mismatches: {len(nan_mismatches)} "
                            f"(first: {nan_mismatches[:3]})"
                        )
                    if per_feature:
                        feature_differences.append(max(per_feature))
                        print(
                            f"    max raw-vs-offline feature diff: {max(per_feature):.3e}"
                        )
        max_diff = max(differences) if differences else 0.0
        summary[task] = {
            "n": len(chosen),
            "max_abs_diff": max_diff,
            "max_feature_diff": max(feature_differences) if feature_differences else None,
        }
        if max_diff > 1e-3:
            failures += 1

    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
