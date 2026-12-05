#!/usr/bin/env python
"""Quantify validation optimism from the leakage found in the default split.

Trains the best baseline configuration for each track/view on the strict
connected-component split (paired source rows and near-duplicate texts cannot
cross train/validation). Uses the already-built label-free bundles; the token
vocabulary was fitted on the original training rows, which is a small,
label-free difference that is documented rather than hidden.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graph_model.datasets.graph_loader import make_loader  # noqa: E402
from graph_model.evaluation.evaluate import write_prediction_file  # noqa: E402
from graph_model.graph_construction import persistence  # noqa: E402
from graph_model.tracks import (  # noqa: E402
    TRACK_ORDER,
    build_all_cohorts,
    group_disjoint_split,
    load_config,
    load_dataset,
)
from graph_model.training.trainer import set_seed, train_model  # noqa: E402

BASELINE_ID = re.compile(
    r"^full_(task1|task2|task5|biscope_ai_only)_(lexical|syntactic)_(gcn|sage|gat)_s42$"
)
OUT_JSON = Path("reports/gnn/generated/strict_results.json")
OUT_MD = Path("reports/gnn/03_strict_split_check.md")


def main() -> None:
    config = load_config("configs/gnn_config.yaml")
    config["split"]["link_source_rows"] = True
    config["split"]["link_near_duplicates"] = True

    results = json.loads(Path("reports/gnn/generated/results.json").read_text(encoding="utf-8"))
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for result in results:
        if not BASELINE_ID.match(result["run_id"]):
            continue
        key = (result["track"], result["view"])
        if key not in best or result["metrics"]["f1_macro"] > best[key]["metrics"]["f1_macro"]:
            best[key] = result

    frame = load_dataset(config)
    cohorts = build_all_cohorts(config, frame)
    splits = {name: group_disjoint_split(cohorts[name], config) for name in cohorts}
    set_seed(int(config["split"]["seed"]))

    strict_results: list[dict[str, Any]] = []
    for name in TRACK_ORDER:
        for view in config["graph"]["views"]:
            baseline = best.get((name, view))
            if baseline is None:
                continue
            cohort = cohorts[name]
            split = splits[name]
            labels = cohort.labels
            bundle = persistence.load_graph_bundle(persistence.artifact_path(config, name, view))
            batch_size = int(config["training"]["batch_size"])
            train_loader = make_loader(
                bundle, list(split["train_ids"]), labels,
                batch_size=batch_size, shuffle=True,
                num_workers=int(config["execution"].get("num_workers", 0)),
            )
            val_loader = make_loader(
                bundle, list(split["validation_ids"]), labels,
                batch_size=batch_size, shuffle=False,
                num_workers=int(config["execution"].get("num_workers", 0)),
            )
            run_id = f"strict_{name}_{view}_{baseline['architecture']}_s42"
            print(f"[strict] {run_id} train={len(train_loader.dataset)} val={len(val_loader.dataset)}")
            result = train_model(
                config=config,
                model_kwargs={
                    "track": name,
                    "view": view,
                    "architecture": baseline["architecture"],
                    "feature_mode": "base",
                    "vocabulary_size": int(bundle["vocabulary_size"]),
                    "vocabulary_sha256": bundle["vocabulary_sha256"],
                    "graph_build_id": bundle["graph_build_id"],
                    "numeric_feature_count": len(bundle["numeric_features"]),
                    "pos_vocab_size": int(bundle.get("pos_vocab_size", 1)),
                },
                train_loader=train_loader,
                val_loader=val_loader,
                run_id=run_id,
                class_names=list(cohort.spec.class_names),
                train_class_counts=split["train_class_counts"],
                seed=int(config["split"]["seed"]),
            )
            write_prediction_file(
                Path(config["output"]["predictions"]) / f"{run_id}_validation.jsonl",
                sample_ids=result.pop("best_sample_ids"),
                probabilities=result.pop("best_probabilities"),
            )
            result.pop("best_truths", None)
            result["baseline_run_id"] = baseline["run_id"]
            result["baseline_f1_macro"] = baseline["metrics"]["f1_macro"]
            strict_results.append(result)
            print(
                f"        default={baseline['metrics']['f1_macro']:.4f} "
                f"strict={result['metrics']['f1_macro']:.4f}"
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(strict_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# Leakage-control check: default vs strict split (validation only)",
        "",
        "The strict split joins rows sharing `source_row_id` or near-identical text so "
        "an original and its paraphrase cannot straddle train/validation. All other "
        "settings are identical to the baseline run named in each row.",
        "",
        "| Track | View | Architecture | Baseline split macro-F1 | Strict split macro-F1 | Change |",
        "|---|---|---|---:|---:|---:|",
    ]
    for result in strict_results:
        delta = result["metrics"]["f1_macro"] - result["baseline_f1_macro"]
        lines.append(
            f"| {result['track']} | {result['view']} | {result['architecture']} | "
            f"{result['baseline_f1_macro']:.4f} | {result['metrics']['f1_macro']:.4f} | "
            f"{delta:+.4f} |"
        )
    lines += ["", f"Machine-readable results: `{OUT_JSON.as_posix()}`.", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Strict-split check written to {OUT_MD}")


if __name__ == "__main__":
    main()
