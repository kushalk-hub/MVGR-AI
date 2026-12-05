"""Convert validated graph records to PyTorch Geometric ``Data`` objects.

Critical differences from the legacy ``graph_engine/gnn/dataset.py`` path:

* dependency edges are NOT symmetrized -- the syntactic view keeps head->child
  direction exactly as built;
* edge attributes (weight, distance, dependency id) are retained on the ``Data``
  object for GAT's ``edge_dim`` and GCN's ``edge_weight``;
* labels and all metadata stay outside the ``Data`` object; ``sample_id`` is an
  alignment key only.

Node numeric features (label-free):
  base: is_stopword, is_punctuation, position_norm, degree_norm
  aug:  base + edge_weight_mean + edge_distance_mean

``pos_ids`` (syntactic view, augmented mode) is a learned POS embedding index
fitted on TRAINING records only. It is metadata about the token, never a label.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data

from graph_model.graph_construction.validation import fast_validate_record

BASE_FEATURES = ("is_stopword", "is_punctuation", "position_norm", "degree_norm")
AUG_FEATURES = BASE_FEATURES + ("edge_weight_mean", "edge_distance_mean")
FEATURE_NAMES = BASE_FEATURES  # backward compatibility for imports


def _dependency_ids(records: list[dict[str, Any]]) -> dict[str, int]:
    labels: set[str] = set()
    for record in records:
        for edge in record["edges"]:
            if edge["edge_type"] == "dependency":
                labels.add(str(edge.get("dependency", "unknown")))
    return {label: index + 1 for index, label in enumerate(sorted(labels))}


def build_pos_vocabulary(records: list[dict[str, Any]]) -> dict[str, int]:
    """Fit a POS-tag lookup on TRAINING records only (index 0 = unknown)."""
    tags: set[str] = set()
    for record in records:
        for node in record["nodes"]:
            tag = node.get("pos")
            if tag:
                tags.add(str(tag))
    return {tag: index + 1 for index, tag in enumerate(sorted(tags))}


def record_to_data(
    record: dict[str, Any],
    vocabulary: Any,
    *,
    view: str,
    dependency_ids: dict[str, int] | None = None,
    feature_mode: str = "base",
    pos_to_index: dict[str, int] | None = None,
) -> Data | None:
    """Build one label-free ``Data`` object. Returns None for empty graphs."""
    fast_validate_record(record, view)
    n_nodes = len(record["nodes"])
    if n_nodes == 0:
        return None
    if feature_mode not in {"base", "aug"}:
        raise ValueError(f"unknown feature_mode {feature_mode!r}")

    token_ids = [vocabulary.encode(node.get("token", "")) for node in record["nodes"]]
    degree = np.zeros(n_nodes, dtype=np.float32)
    incident_weight = np.zeros(n_nodes, dtype=np.float32)
    incident_distance = np.zeros(n_nodes, dtype=np.float32)
    incident_count = np.zeros(n_nodes, dtype=np.float32)
    for edge in record["edges"]:
        source, target = int(edge["source"]), int(edge["target"])
        degree[source] += 1.0
        degree[target] += 1.0
        incident_weight[source] += float(edge.get("weight", 1.0))
        incident_weight[target] += float(edge.get("weight", 1.0))
        incident_distance[source] += float(edge.get("distance", 1))
        incident_distance[target] += float(edge.get("distance", 1))
        incident_count[source] += 1.0
        incident_count[target] += 1.0

    positions = np.asarray(
        [float(node.get("position", index)) for index, node in enumerate(record["nodes"])],
        dtype=np.float32,
    )
    max_position = max(float(positions.max()), 1.0)
    max_degree = max(float(degree.max()), 1.0)
    max_weight = max([float(edge.get("weight", 1.0)) for edge in record["edges"]] or [1.0])
    max_distance = max([float(edge.get("distance", 1)) for edge in record["edges"]] or [1.0])
    weight_mean = incident_weight / np.maximum(incident_count, 1.0) / max_weight
    distance_mean = incident_distance / np.maximum(incident_count, 1.0) / max_distance

    base_columns = [
        np.asarray([1.0 if node.get("is_stopword") else 0.0 for node in record["nodes"]], dtype=np.float32),
        np.asarray([1.0 if node.get("node_type") == "punctuation" else 0.0 for node in record["nodes"]], dtype=np.float32),
        positions / max_position,
        degree / max_degree,
    ]
    columns = list(base_columns)
    if feature_mode == "aug":
        columns.extend([weight_mean.astype(np.float32), distance_mean.astype(np.float32)])
    numeric = np.stack(columns, axis=1)

    sources: list[int] = []
    targets: list[int] = []
    weights: list[float] = []
    distances: list[float] = []
    rel_ids: list[int] = []
    for edge in record["edges"]:
        source, target = int(edge["source"]), int(edge["target"])
        if source == target:
            continue
        weight = float(edge.get("weight", 1.0)) / max_weight
        distance = float(edge.get("distance", 1)) / max_distance
        rel_id = int((dependency_ids or {}).get(str(edge.get("dependency", "unknown")), 0))
        if view == "lexical":
            # Co-occurrence is undirected: represent both directions.
            sources.extend([source, target])
            targets.extend([target, source])
            weights.extend([weight, weight])
            distances.extend([distance, distance])
            rel_ids.extend([0, 0])
        else:
            # Syntactic: preserve head -> child direction exactly.
            sources.append(source)
            targets.append(target)
            weights.append(weight)
            distances.append(distance)
            rel_ids.append(rel_id)

    edge_index = (
        torch.tensor([sources, targets], dtype=torch.long)
        if sources else torch.empty((2, 0), dtype=torch.long)
    )
    edge_attr = (
        torch.tensor(list(zip(weights, distances)), dtype=torch.float32)
        if weights else torch.empty((0, 2), dtype=torch.float32)
    )
    if feature_mode == "aug" and view == "syntactic" and pos_to_index:
        pos_ids = [int(pos_to_index.get(str(node.get("pos", "")), 0)) for node in record["nodes"]]
    else:
        pos_ids = [0] * n_nodes

    return Data(
        x=torch.from_numpy(numeric).contiguous(),
        token_ids=torch.tensor(token_ids, dtype=torch.long),
        pos_ids=torch.tensor(pos_ids, dtype=torch.long),
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_rel=torch.tensor(rel_ids, dtype=torch.long),
        sample_id=str(record["sample_id"]),
        num_nodes=n_nodes,
    )


def records_to_graphs(
    records: list[dict[str, Any]],
    vocabulary: Any,
    *,
    view: str,
    feature_mode: str = "base",
    fit_records: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Data], list[str], dict[str, int]]:
    """Return (graphs_by_sample_id, empty_sample_ids, pos_vocabulary).

    ``fit_records`` must be the TRAINING records when ``feature_mode='aug'``;
    the POS lookup is a learned preprocessing artifact and cannot see
    validation text.
    """
    dependency_ids = _dependency_ids(records) if view == "syntactic" else {}
    pos_to_index = (
        build_pos_vocabulary(fit_records if fit_records is not None else [])
        if feature_mode == "aug" and view == "syntactic"
        else {}
    )
    graphs: dict[str, Data] = {}
    empty: list[str] = []
    for record in records:
        sample_id = str(record["sample_id"])
        data = record_to_data(
            record, vocabulary, view=view, dependency_ids=dependency_ids,
            feature_mode=feature_mode, pos_to_index=pos_to_index,
        )
        if data is None:
            empty.append(sample_id)
        else:
            graphs[sample_id] = data
    return graphs, empty, pos_to_index
