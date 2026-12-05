#!/usr/bin/env python
"""Validation-only probability ensembling from saved predictions (no retraining).

Reports fixed-threshold 0.5 and a validation-selected threshold separately.
Averaging is done over all full-grid runs of a group, so no architecture is
selected using validation labels inside this script.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graph_model.evaluation.metrics import compute_metrics  # noqa: E402
from graph_model.evaluation.threshold import sweep_threshold  # noqa: E402
from graph_model.tracks import (  # noqa: E402
    TRACK_ORDER,
    build_all_cohorts,
    load_config,
    load_dataset,
)

RESULTS = Path("reports/gnn/generated/results.json")
PRED_DIR = Path("reports/gnn/generated/predictions")
OUT_JSON = Path("reports/gnn/generated/ensemble_results.json")
OUT_MD = Path("reports/gnn/04_ensemble_check.md")
RUN_ID = re.compile(r"^full_(?P<variant>[a-z]+_)?(?P<track>task1|task2|task5|biscope_ai_only)_(?P<view>lexical|syntactic)_(?P<arch>gcn|sage|gat)_s(?P<seed>\d+)$")


def read_probs(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            values[str(record["sample_id"])] = float(record["probability"])
    return values


def main() -> None:
    global RESULTS, PRED_DIR, OUT_JSON, OUT_MD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true",
                        help="use leakage-free strict-split predictions/results")
    args = parser.parse_args()
    if args.strict:
        strict_root = Path("reports/gnn/generated/strict")
        RESULTS = strict_root / "results.json"
        PRED_DIR = strict_root / "predictions"
        OUT_JSON = strict_root / "ensemble_results.json"
        OUT_MD = Path("reports/gnn/07_strict_ensemble_check.md")
    config = load_config("configs/gnn_config.yaml")
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    frame = load_dataset(config)
    cohorts = build_all_cohorts(config, frame)
    labels = {name: cohort.labels for name, cohort in cohorts.items()}

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for result in results:
        match = RUN_ID.match(result["run_id"])
        if not match:
            continue
        variant = match.group("variant") or "base"
        # Strict grids contain one finalist per track/view/variant, so group
        # across the four modeling variants to obtain a meaningful ensemble.
        label = "all_strict_variants" if args.strict else variant.rstrip("_")
        key = (match.group("track"), match.group("view"), label)
        groups.setdefault(key, []).append(result)

    rows: list[dict[str, Any]] = []
    for (track, view, variant), items in sorted(groups.items()):
        if len(items) < 2:  # an ensemble needs multiple members
            continue
        per_sample: dict[str, list[float]] = {}
        for item in items:
            path = PRED_DIR / f"{item['run_id']}_validation.jsonl"
            if not path.exists():
                continue
            for sample_id, probability in read_probs(path).items():
                per_sample.setdefault(sample_id, []).append(probability)
        sample_ids = sorted(per_sample)
        probabilities = [sum(per_sample[sid]) / len(per_sample[sid]) for sid in sample_ids]
        truth = [labels[track][sid] for sid in sample_ids]
        fixed = compute_metrics(truth, probabilities, threshold=0.5)
        tuned = sweep_threshold(truth, probabilities)
        rows.append({
            "track": track,
            "view": view,
            "variant": variant,
            "members": [item["run_id"] for item in items],
            "sample_ids": sample_ids,
            "probabilities": probabilities,
            "truth": truth,
            "fixed": fixed,
            "tuned": tuned,
        })

    # Two-view ensemble: average the per-view ensemble probabilities.
    for track in TRACK_ORDER:
        for variant in sorted({v for t, _, v in groups}):
            views = [r for r in rows if r["track"] == track and r["variant"] == variant]
            if len(views) < 2:
                continue
            mapping: dict[str, list[float]] = {}
            for row in views:
                for sid, prob in zip(row["sample_ids"], row["probabilities"]):
                    mapping.setdefault(sid, []).append(prob)
            sample_ids = sorted(mapping)
            probabilities = [sum(mapping[s]) / len(mapping[s]) for s in sample_ids]
            truth = [labels[track][s] for s in sample_ids]
            rows.append({
                "track": track,
                "view": "lexical+syntactic",
                "variant": variant,
                "members": [member for row in views for member in row["members"]],
                "sample_ids": sample_ids,
                "probabilities": probabilities,
                "truth": truth,
                "fixed": compute_metrics(truth, probabilities, threshold=0.5),
                "tuned": sweep_threshold(truth, probabilities),
            })

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    scope = "strict leakage-free split" if args.strict else "default group_id split"
    lines = [
        f"# Validation-only probability ensembles ({scope}, no retraining)",
        "",
        ("Strict mode: members are the finalist runs of all four modeling variants "
         "(strict augedge, frozen bert-tiny, dep-label, focal). "
         if args.strict else
         "Members are all full-grid runs of the named variant. ")
        + "Tuned thresholds are selected on the same validation split and are optimistic.",
        "",
        "| Track | View | Variant | Members | Fixed-0.5 macro-F1 | Tuned macro-F1 | Threshold |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['track']} | {row['view']} | {row['variant']} | {len(row['members'])} | "
            f"{row['fixed']['f1_macro']:.4f} | {row['tuned']['tuned_f1_macro']:.4f} | "
            f"{row['tuned']['tuned_threshold']:.2f} |"
        )
    lines += ["", f"Machine-readable details: `{OUT_JSON.as_posix()}`.", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Ensemble check written to {OUT_MD}")


if __name__ == "__main__":
    main()
