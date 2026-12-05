"""Track definitions, cohort selection and family-disjoint split generation.

Every function here operates on metadata columns only. The returned cohort
carries ``sample_id``, ``text``, ``y`` (binary int) and ``group_id``; the label
is joined for training/evaluation and is NEVER written into a graph record or
a model node/edge feature.

No approved manifest in this checkout validly covers all four tracks on
``10000.csv`` (see the audit report), so we build documented, reproducible
group-disjoint splits ourselves. The test split is intentionally left empty.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

BISCOPE = "biscope_ai_only"
TRACK_ORDER = ("task1", "task2", "task5", BISCOPE)


@dataclass(frozen=True)
class TrackSpec:
    name: str
    target_name: str
    class_names: tuple[str, str]
    positive_class: int
    source_tasks: tuple[str, ...]
    description: str
    text_type_map: dict[str, int] = field(default_factory=dict)
    human_control_filter: dict[str, str] = field(default_factory=dict)


@dataclass
class Cohort:
    spec: TrackSpec
    frame: pd.DataFrame  # columns: sample_id, text, y, group_id, source_row_id
    n_human_controls: int = 0

    @property
    def sample_ids(self) -> list[str]:
        return self.frame["sample_id"].tolist()

    @property
    def labels(self) -> dict[str, int]:
        return dict(zip(self.frame["sample_id"], self.frame["y"].astype(int)))

    def class_counts(self) -> dict[str, int]:
        counts = self.frame["y"].value_counts().to_dict()
        return {
            self.spec.class_names[0]: int(counts.get(0, 0)),
            self.spec.class_names[1]: int(counts.get(1, 0)),
        }


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else Path("configs/gnn_config.yaml")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config.get("execution", {}).get("device") != "cpu":
        raise ValueError("gnn_config.yaml execution.device must be 'cpu'")
    return config


def load_dataset(config: dict[str, Any]) -> pd.DataFrame:
    path = Path(config["dataset"]["path"])
    frame = pd.read_csv(path, dtype=str)
    id_col = config["dataset"]["id_column"]
    text_col = config["dataset"]["text_column"]
    missing = {id_col, text_col} - set(frame.columns)
    if missing:
        raise ValueError(f"dataset is missing required columns {sorted(missing)}")
    if frame[id_col].duplicated().any():
        raise ValueError("duplicate sample_id values in dataset")
    expected = config["dataset"].get("sha256")
    if expected:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"dataset sha256 mismatch: expected {expected}, got {actual}")
    return frame


def _track_specs(config: dict[str, Any]) -> dict[str, TrackSpec]:
    specs: dict[str, TrackSpec] = {}
    for name, raw in config["tracks"].items():
        specs[name] = TrackSpec(
            name=name,
            target_name=str(raw["target_name"]),
            class_names=tuple(raw["class_names"]),
            positive_class=int(raw["positive_class"]),
            source_tasks=tuple(raw["source_tasks"]),
            description=str(raw["description"]),
            text_type_map={str(k): int(v) for k, v in raw.get("text_type_map", {}).items()},
            human_control_filter={str(k): str(v) for k, v in raw.get("human_control_filter", {}).items()},
        )
    return specs


def build_cohort(frame: pd.DataFrame, spec: TrackSpec) -> Cohort:
    """Select one track's rows and derive its verified binary target."""
    subset = frame[frame["source_task"].isin(spec.source_tasks)].copy()
    if subset.empty:
        raise ValueError(f"no rows for track {spec.name}")

    if spec.name == BISCOPE:
        # Primary target is AI original vs AI paraphrase. Human rows are excluded
        # from training and reported separately as controls.
        control_mask = pd.Series(True, index=subset.index)
        for column, value in spec.human_control_filter.items():
            control_mask &= subset[column].fillna("<NA>").astype(str) == value
        n_controls = int(control_mask.sum())
        subset = subset[~control_mask].copy()
        mapping = spec.text_type_map
        unknown = set(subset["text_type"].astype(str)) - set(mapping)
        if unknown:
            raise ValueError(f"BiScope AI-only cohort has unmapped text_type values {unknown}")
        subset["y"] = subset["text_type"].astype(str).map(mapping).astype(int)
        # Guard: the AI-only cohort must remain label==1 throughout.
        if not (subset["label"].astype(str) == "1").all():
            raise ValueError("BiScope AI-only cohort contains non label=1 rows")
    else:
        # PADBen tracks use the verified binary `label` directly.
        bad = set(subset["label"].astype(str)) - {"0", "1"}
        if bad:
            raise ValueError(f"track {spec.name} has non-binary label values {bad}")
        subset["y"] = subset["label"].astype(int)
        n_controls = 0

    if subset["y"].nunique() < 2:
        raise ValueError(f"track {spec.name} does not contain both target classes")

    cohort_frame = subset[["sample_id", "text", "y", "group_id", "source_row_id"]].copy()
    cohort_frame["sample_id"] = cohort_frame["sample_id"].astype(str)
    cohort_frame["text"] = cohort_frame["text"].fillna("").astype(str)
    cohort_frame["group_id"] = cohort_frame["group_id"].astype(str)
    cohort_frame = cohort_frame.sort_values("sample_id").reset_index(drop=True)
    return Cohort(spec=spec, frame=cohort_frame, n_human_controls=n_controls)


def build_all_cohorts(config: dict[str, Any], frame: pd.DataFrame) -> dict[str, Cohort]:
    specs = _track_specs(config)
    return {name: build_cohort(frame, specs[name]) for name in TRACK_ORDER if name in specs}


def _normalized_text(text: str) -> str:
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def connected_split_groups(cohort_frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, str]:
    """Leakage-safe groups: connected components over metadata and text.

    Rows are linked when they share ``group_id`` (always), share
    ``source_row_id`` (when enabled, catches paired originals/paraphrases), or
    are near-duplicates by TF-IDF cosine (when enabled, catches BiScope
    original/paraphrase pairs whose ``group_id`` is unique per row).
    """
    ids = cohort_frame["sample_id"].astype(str).tolist()
    parent = {sample_id: sample_id for sample_id in ids}

    def find(sample_id: str) -> str:
        while parent[sample_id] != sample_id:
            parent[sample_id] = parent[parent[sample_id]]
            sample_id = parent[sample_id]
        return sample_id

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for _, group in cohort_frame.groupby("group_id", sort=False):
        members = group["sample_id"].astype(str).tolist()
        for member in members[1:]:
            union(members[0], member)

    split_cfg = config["split"]
    if split_cfg.get("link_source_rows", False):
        source_keys = cohort_frame["source_row_id"].astype(str)
        for _, group in cohort_frame.groupby(source_keys, sort=False):
            members = group["sample_id"].astype(str).tolist()
            for member in members[1:]:
                union(members[0], member)

    if split_cfg.get("link_near_duplicates", False):
        from sklearn.feature_extraction.text import TfidfVectorizer

        texts = [_normalized_text(text) for text in cohort_frame["text"]]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        matrix = vectorizer.fit_transform(texts)
        similarities = (matrix @ matrix.T).tocoo()
        threshold = float(split_cfg.get("near_duplicate_threshold", 0.85))
        for row, column, score in zip(similarities.row, similarities.col, similarities.data):
            if row < column and score >= threshold:
                union(ids[row], ids[column])

    return {sample_id: find(sample_id) for sample_id in ids}


def group_disjoint_split(
    cohort: Cohort, config: dict[str, Any]
) -> dict[str, Any]:
    """Stratified, group-disjoint 80/20 split. Test is locked (empty).

    By default groups are ``group_id`` values. With ``link_source_rows`` and/or
    ``link_near_duplicates`` enabled, groups are connected components that also
    join paired source rows and near-identical texts, preventing original and
    paraphrase pairs from straddling train/validation.
    """
    split_cfg = config["split"]
    frame = cohort.frame
    strict = bool(
        split_cfg.get("link_source_rows", False)
        or split_cfg.get("link_near_duplicates", False)
    )
    if strict:
        group_col = "_strict_split_group"
        frame = frame.copy()
        frame[group_col] = frame["sample_id"].map(connected_split_groups(frame, config))
    else:
        group_col = split_cfg["group_column"]
    if group_col not in frame.columns:
        raise ValueError(f"cohort has no {group_col!r} column")
    val_fraction = float(split_cfg["validation_fraction"])
    seed = int(split_cfg["seed"])
    test_fraction = float(split_cfg.get("test_fraction", 0.0))
    if test_fraction:
        raise ValueError("test split is locked in this stage; set test_fraction=0")

    rng = np.random.default_rng(seed)
    group_label = (
        frame.groupby(group_col)["y"]
        .agg(lambda values: int(values.mode().iloc[0]))
        .sort_index()
    )
    train_groups: list[str] = []
    val_groups: list[str] = []
    for label in sorted(group_label.unique()):
        groups = group_label[group_label == label].index.to_numpy(dtype=str)
        rng.shuffle(groups)
        n_val = max(1, int(round(len(groups) * val_fraction)))
        if n_val >= len(groups):  # keep at least one train group per class
            n_val = len(groups) - 1
        val_groups.extend(groups[:n_val].tolist())
        train_groups.extend(groups[n_val:].tolist())

    train_set, val_set = set(train_groups), set(val_groups)
    if train_set & val_set:
        raise AssertionError("group-disjoint split produced overlapping groups")
    train_ids = frame.loc[frame[group_col].isin(train_set), "sample_id"].tolist()
    val_ids = frame.loc[frame[group_col].isin(val_set), "sample_id"].tolist()
    labels = cohort.labels
    return {
        "method": split_cfg["method"],
        "seed": seed,
        "group_column": group_col,
        "validation_fraction": val_fraction,
        "train_ids": sorted(train_ids),
        "validation_ids": sorted(val_ids),
        "test_ids": [],
        "train_class_counts": {
            str(k): int(v) for k, v in pd.Series([labels[i] for i in train_ids]).value_counts().items()
        },
        "validation_class_counts": {
            str(k): int(v) for k, v in pd.Series([labels[i] for i in val_ids]).value_counts().items()
        },
    }


def k_fold_group_splits(
    cohort: Cohort, config: dict[str, Any], n_splits: int = 3
) -> list[dict[str, Any]]:
    """Stratified group k-fold splits with a locked (empty) test partition.

    Uses the same leakage-safe component grouping as ``group_disjoint_split``.
    Groups are assigned round-robin within each modal-label stratum so every
    fold keeps both classes whenever the cohort allows it.
    """
    split_cfg = config["split"]
    frame = cohort.frame
    strict = bool(
        split_cfg.get("link_source_rows", False)
        or split_cfg.get("link_near_duplicates", False)
    )
    if strict:
        frame = frame.copy()
        frame["_strict_split_group"] = frame["sample_id"].map(
            connected_split_groups(frame, config)
        )
        group_col = "_strict_split_group"
    else:
        group_col = split_cfg["group_column"]

    rng = np.random.default_rng(int(split_cfg["seed"]))
    group_label = frame.groupby(group_col)["y"].agg(
        lambda values: int(values.mode().iloc[0])
    )
    assignment: dict[str, int] = {}
    for label in sorted(group_label.unique()):
        groups = group_label[group_label == label].index.to_numpy(dtype=str)
        rng.shuffle(groups)
        for index, group in enumerate(groups):
            assignment[str(group)] = index % n_splits

    labels = cohort.labels
    folds: list[dict[str, Any]] = []
    for fold in range(n_splits):
        validation_groups = {group for group, assigned in assignment.items() if assigned == fold}
        train_groups = set(assignment) - validation_groups
        train_ids = sorted(frame.loc[frame[group_col].isin(train_groups), "sample_id"].tolist())
        val_ids = sorted(frame.loc[frame[group_col].isin(validation_groups), "sample_id"].tolist())
        folds.append({
            "method": "group_k_fold",
            "fold": fold,
            "n_splits": n_splits,
            "seed": int(split_cfg["seed"]),
            "group_column": group_col,
            "train_ids": train_ids,
            "validation_ids": val_ids,
            "test_ids": [],
            "train_class_counts": {
                str(k): int(v) for k, v in pd.Series([labels[i] for i in train_ids]).value_counts().items()
            },
            "validation_class_counts": {
                str(k): int(v) for k, v in pd.Series([labels[i] for i in val_ids]).value_counts().items()
            },
        })
    return folds


def split_manifest_payload(
    cohort: Cohort, split: dict[str, Any], dataset_sha256: str
) -> dict[str, Any]:
    return {
        "track": cohort.spec.name,
        "target_name": cohort.spec.target_name,
        "class_names": list(cohort.spec.class_names),
        "dataset_sha256": dataset_sha256,
        "cohort_sha256": hashlib.sha256(
            "\n".join(cohort.sample_ids).encode("utf-8")
        ).hexdigest(),
        "cohort_size": len(cohort.frame),
        "class_counts": cohort.class_counts(),
        "n_human_controls_excluded": cohort.n_human_controls,
        **split,
    }


def write_split_manifests(
    cohorts: dict[str, Cohort], config: dict[str, Any], frame: pd.DataFrame
) -> dict[str, dict[str, Any]]:
    out_dir = Path(config["output"]["manifests"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_sha = config["dataset"]["sha256"]
    result: dict[str, dict[str, Any]] = {}
    for name, cohort in cohorts.items():
        split = group_disjoint_split(cohort, config)
        payload = split_manifest_payload(cohort, split, dataset_sha)
        (out_dir / f"split_{name}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        result[name] = payload
    return result
