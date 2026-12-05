#!/usr/bin/env python
"""Read-only leakage audit for the GNN branch.

Checks, per track:
  * group_id overlap between train and validation (must be zero);
  * exact and normalized-duplicate text crossing the split;
  * shared source_row_id crossing the split (paired originals/paraphrases);
  * near-duplicate texts (TF-IDF cosine >= 0.85) crossing the split;
  * whether unused protected metadata columns trivially determine the label.

Nothing is trained here. The audit writes a JSON artifact and a Markdown report.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graph_model.tracks import (  # noqa: E402
    TRACK_ORDER,
    build_all_cohorts,
    group_disjoint_split,
    load_config,
    load_dataset,
)

CONFIG_PATH = "configs/gnn_config.yaml"
REPORT_JSON = Path("reports/gnn/generated/leakage_audit.json")
REPORT_MD = Path("reports/gnn/02_leakage_audit.md")
PROTECTED_COLUMNS = (
    "source_dataset", "source_task", "text_type", "paraphrase_status",
    "domain", "ai_model", "padben_split", "split", "source_row_id",
    "graph_category",
)


def normalize(text: str) -> str:
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def near_duplicate_pairs(train_texts: list[str], val_texts: list[str], threshold: float) -> list[dict[str, Any]]:
    if not train_texts or not val_texts:
        return []
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    matrix = vectorizer.fit_transform(train_texts + val_texts)
    train_matrix = matrix[:len(train_texts)]
    val_matrix = matrix[len(train_texts):]
    pairs: list[dict[str, Any]] = []
    for index in range(val_matrix.shape[0]):
        similarities = (val_matrix[index] @ train_matrix.T).toarray().ravel()
        if similarities.size == 0:
            continue
        best_index = int(np.argmax(similarities))
        score = float(similarities[best_index])
        if score >= threshold:
            pairs.append({
                "validation_index": index,
                "train_index": best_index,
                "cosine": round(score, 4),
            })
    return pairs


def column_purity(frame: pd.DataFrame, column: str) -> dict[str, Any] | None:
    if column not in frame.columns:
        return None
    grouped = frame.groupby(frame[column].fillna("<NA>").astype(str))["y"].agg(
        ["size", lambda values: values.value_counts(normalize=True).max()]
    )
    grouped.columns = ["n", "max_class_share"]
    dominant = grouped["max_class_share"].max()
    return {
        "n_unique": int(grouped.shape[0]),
        "max_class_share": round(float(dominant), 4),
        "n_groups_at_max_share": int((grouped["max_class_share"] >= dominant - 1e-12).sum()),
    }


def audit_cohort(cohort: Any, split: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    train_ids = set(split["train_ids"])
    val_ids = set(split["validation_ids"])
    train = cohort.frame[cohort.frame["sample_id"].isin(train_ids)].copy()
    val = cohort.frame[cohort.frame["sample_id"].isin(val_ids)].copy()

    train_groups = set(train["group_id"])
    val_groups = set(val["group_id"])
    meta = frame.set_index("sample_id")

    train_norm = {normalize(text): sid for sid, text in zip(train["sample_id"], train["text"])}
    val_norm = {normalize(text): sid for sid, text in zip(val["sample_id"], val["text"])}
    exact_cross = sorted(set(train_norm) & set(val_norm))

    train_sources = set(meta.loc[train["sample_id"], "source_row_id"].astype(str))
    val_sources = set(meta.loc[val["sample_id"], "source_row_id"].astype(str))
    source_cross = sorted(train_sources & val_sources)

    pairs = near_duplicate_pairs(
        [normalize(text) for text in train["text"]],
        [normalize(text) for text in val["text"]],
        threshold=0.85,
    )
    examples = []
    for pair in pairs[:5]:
        examples.append({
            "validation_id": str(val.iloc[pair["validation_index"]]["sample_id"]),
            "train_id": str(train.iloc[pair["train_index"]]["sample_id"]),
            "cosine": pair["cosine"],
            "validation_label": int(val.iloc[pair["validation_index"]]["y"]),
            "train_label": int(train.iloc[pair["train_index"]]["y"]),
        })

    protected = {}
    labelled = meta.loc[cohort.frame["sample_id"], list(PROTECTED_COLUMNS) + ["label"]].copy()
    labelled["y"] = cohort.frame["y"].to_numpy()
    for column in PROTECTED_COLUMNS:
        purity = column_purity(labelled, column)
        if purity is not None:
            protected[column] = purity

    return {
        "track": cohort.spec.name,
        "n_train": len(train),
        "n_validation": len(val),
        "n_groups": int(cohort.frame["group_id"].nunique()),
        "median_group_size": float(cohort.frame["group_id"].value_counts().median()),
        "max_group_size": int(cohort.frame["group_id"].value_counts().max()),
        "group_overlap": sorted(train_groups & val_groups),
        "exact_duplicate_texts_crossing_split": len(exact_cross),
        "duplicate_examples": [
            {"normalized_text": text[:120], "train_id": train_norm[text], "validation_id": val_norm[text]}
            for text in exact_cross[:5]
        ],
        "shared_source_row_ids": len(source_cross),
        "source_row_id_examples": sorted(source_cross)[:5],
        "near_duplicate_validation_rows": len(pairs),
        "near_duplicate_examples": examples,
        "protected_column_purity": protected,
    }


def main() -> None:
    global REPORT_JSON, REPORT_MD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true",
                        help="audit the leakage-safe connected-component split")
    args = parser.parse_args()
    config = load_config(CONFIG_PATH)
    if args.strict:
        config["split"]["link_source_rows"] = True
        config["split"]["link_near_duplicates"] = True
        REPORT_JSON = REPORT_JSON.with_name("leakage_audit_strict.json")
        REPORT_MD = REPORT_MD.with_name("02_leakage_audit_strict.md")
    frame = load_dataset(config)
    cohorts = build_all_cohorts(config, frame)
    results = [
        audit_cohort(cohorts[name], group_disjoint_split(cohorts[name], config), frame)
        for name in TRACK_ORDER if name in cohorts
    ]
    payload = {
        "dataset_sha256": config["dataset"]["sha256"],
        "split_method": config["split"]["method"],
        "split_seed": config["split"]["seed"],
        "tracks": results,
        "notes": [
            "group_overlap must be empty; non-empty means the group-disjoint split is broken.",
            "exact_duplicate_texts_crossing_split and near_duplicate_validation_rows are "
            "leakage indicators: the model can memorize a validation text seen in training.",
            "shared_source_row_ids matter when a row is an original and another its paraphrase.",
            "protected_column_purity measures label predictability from metadata we do NOT use "
            "as features; high purity explains why those columns must stay excluded.",
            "Validation threshold tuning after validation checkpoint selection is a second form "
            "of selection optimism (double-dipping), mitigated by reporting fixed 0.5 too.",
        ],
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    mode = "strict connected-component split" if args.strict else "default group_id split"
    lines = [
        f"# MVGR-AI — leakage audit ({mode}, validation-only GNN branch)",
        "",
        f"Dataset SHA-256: `{payload['dataset_sha256']}`. Split: `{payload['split_method']}`, "
        f"seed `{payload['split_seed']}` ({mode}). Test split is locked (empty).",
        "",
        "| Track | Groups | Median / max group size | Group overlap | Exact duplicate texts | Shared source_row_id | Near-duplicate val rows |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        lines.append(
            f"| {item['track']} | {item['n_groups']} | "
            f"{item['median_group_size']:.0f} / {item['max_group_size']} | "
            f"{len(item['group_overlap'])} | "
            f"{item['exact_duplicate_texts_crossing_split']} | "
            f"{item['shared_source_row_ids']} | {item['near_duplicate_validation_rows']} |"
        )
    lines += ["", "## Protected metadata purity (excluded from all model features)", "",
              "A value of 1.0 means the column alone perfectly predicts the track label.",
              "", "| Track | Column | Unique values | Max class share |", "|---|---|---:|---:|"]
    for item in results:
        for column, purity in item["protected_column_purity"].items():
            if purity["max_class_share"] >= 0.95:
                lines.append(
                    f"| {item['track']} | `{column}` | {purity['n_unique']} | "
                    f"{purity['max_class_share']:.4f} |"
                )
    lines += ["", "## Interpretation", ""]
    lines += [f"- {note}" for note in payload["notes"]]
    lines += ["", f"Machine-readable details: `{REPORT_JSON.as_posix()}`.", ""]
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Leakage audit written to {REPORT_MD}")


if __name__ == "__main__":
    main()
