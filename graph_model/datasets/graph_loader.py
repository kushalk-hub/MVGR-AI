"""Loaders that keep graph structure and labels strictly separate.

Labels live in a manifest dict keyed by ``sample_id``. A ``DataLoader`` collate
pairs a PyG ``Batch`` of label-free graphs with a parallel float label tensor;
labels never become node/edge features and never enter the model forward pass
except through the loss.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch

from graph_engine.graph_export.export import read_export
from graph_model.datasets.graph_dataset import AUG_FEATURES, BASE_FEATURES, records_to_graphs
from graph_model.datasets.vocabulary import TokenVocabulary
from graph_model.graph_construction import persistence


class LabeledGraphDataset(Dataset):
    def __init__(self, graphs: dict[str, Any], ids: list[str], labels: dict[str, int]):
        self.items: list[tuple[Any, float]] = []
        self.missing_ids: list[str] = []
        for sample_id in ids:
            if sample_id in graphs and sample_id in labels:
                self.items.append((graphs[sample_id], float(labels[sample_id])))
            else:
                self.missing_ids.append(sample_id)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[Any, float]:
        return self.items[index]


def collate_labeled(batch: list[tuple[Any, float]]) -> tuple[Batch, torch.Tensor]:
    graphs, labels = zip(*batch)
    return Batch.from_data_list(list(graphs)), torch.tensor(labels, dtype=torch.float32)


def load_view_records(
    config: dict[str, Any], build_report: dict[str, Any], view: str
) -> list[dict[str, Any]]:
    output_root = Path(config["graph"]["output_root"])
    manifest = build_report["manifests"][view]
    jsonl = output_root / manifest["graph_build_id"] / f"{view}.jsonl"
    return list(read_export(jsonl))


def prepare_track_view(
    *,
    config: dict[str, Any],
    build_report: dict[str, Any],
    track: str,
    view: str,
    train_ids: list[str],
    all_ids: list[str],
    labels: dict[str, int],
    feature_mode: str = "base",
) -> dict[str, Any]:
    """Fit train-only vocab, build label-free Data objects, save a .pt bundle."""
    records = load_view_records(config, build_report, view)
    train_set = set(train_ids)
    train_records = [record for record in records if str(record["sample_id"]) in train_set]
    vocab_cfg = config["model"]["vocabulary"]
    vocabulary = TokenVocabulary.fit(
        train_records,
        min_count=int(vocab_cfg["min_count"]),
        max_size=int(vocab_cfg["max_size"]),
    )

    track_set = set(all_ids)
    track_records = [record for record in records if str(record["sample_id"]) in track_set]
    graphs, empty_ids, pos_to_index = records_to_graphs(
        track_records, vocabulary, view=view,
        feature_mode=feature_mode, fit_records=train_records,
    )
    feature_names = list(AUG_FEATURES if feature_mode == "aug" else BASE_FEATURES)
    rel_sizes = [
        int(graph.edge_rel.max()) + 1
        for graph in graphs.values()
        if hasattr(graph, "edge_rel") and graph.edge_rel.numel() > 0
    ]
    rel_vocab_size = max(rel_sizes) if rel_sizes else 1

    build_id = build_report["manifests"][view]["graph_build_id"]
    bundle_path = persistence.artifact_path(config, track, view, feature_mode=feature_mode)
    persistence.save_graph_bundle(
        bundle_path,
        graphs=graphs,
        view=view,
        vocabulary_size=vocabulary.size,
        vocabulary_sha256=vocabulary.sha256,
        build_id=build_id,
        numeric_features=feature_names,
        feature_mode=feature_mode,
        pos_vocab_size=len(pos_to_index) + 1 if pos_to_index else 1,
        rel_vocab_size=rel_vocab_size,
    )
    suffix = "" if feature_mode == "base" else f"_{feature_mode}"
    vocab_path = Path(config["output"]["root"]) / "vocabularies" / f"{track}_{view}_vocab{suffix}.json"
    vocabulary.save(vocab_path)
    if pos_to_index:
        persistence.write_json(
            Path(config["output"]["root"]) / "vocabularies" / f"{track}_{view}_pos_vocab{suffix}.json",
            {"pos_to_index": pos_to_index},
        )

    return {
        "track": track,
        "view": view,
        "feature_mode": feature_mode,
        "bundle_path": str(bundle_path),
        "bundle": persistence.bundle_info(bundle_path),
        "vocabulary_path": str(vocab_path),
        "vocabulary_size": vocabulary.size,
        "vocabulary_sha256": vocabulary.sha256,
        "numeric_features": feature_names,
        "pos_vocab_size": len(pos_to_index) + 1 if pos_to_index else 1,
        "rel_vocab_size": rel_vocab_size,
        "train_records": len(train_records),
        "track_records": len(track_records),
        "graphs_built": len(graphs),
        "empty_graphs": empty_ids,
        "labels": labels,
    }


def make_loader(
    bundle: dict[str, Any],
    ids: list[str],
    labels: dict[str, int],
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    dataset = LabeledGraphDataset(bundle["graphs"], ids, labels)
    if dataset.missing_ids:
        raise ValueError(
            f"{len(dataset.missing_ids)} graph ids missing from bundle "
            f"(e.g. {dataset.missing_ids[:3]})"
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_labeled,
    )


def write_preparation_manifest(
    config: dict[str, Any], prepared: dict[str, Any], *, suffix: str = ""
) -> Path:
    serializable: dict[str, Any] = {}
    for key, value in prepared.items():
        entry = {k: v for k, v in value.items() if k != "labels"}
        serializable[key] = entry
    name = "dataset_preparation" + (f"_{suffix}" if suffix else "") + ".json"
    path = Path(config["output"]["manifests"]) / name
    return persistence.write_json(path, serializable)
