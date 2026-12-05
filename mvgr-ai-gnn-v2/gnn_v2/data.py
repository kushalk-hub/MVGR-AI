"""Label-free, relation-aware graph bundles for GNN v2.

Everything here consumes only ``sample_id`` / ``text``-derived graph records.
Labels, source, task, family, text_type and split never enter a ``Data`` object.
Vocabularies (token, POS, dependency relations) are fitted on the strict
training rows only.

Graph modifications (experiment GNN-07) are produced as independent bundles:
``base``, ``semantic``, ``longdist``, ``relspecific`` and ``position``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data

from graph_engine.graph_export.export import read_export
from graph_model.datasets.vocabulary import TokenVocabulary
from graph_model.graph_construction.validation import fast_validate_record
from graph_model.tracks import build_all_cohorts, group_disjoint_split, load_dataset

GRAPH_MODS = ("base", "semantic", "longdist", "relspecific", "position")
BERT_DIM = 128
SELF_LOOP_KIND = "self_loop"
EXTRA_MARKER = "_v2_extra"


def read_view_records_v2(config: dict[str, Any], build_report: dict[str, Any],
                         view: str) -> list[dict[str, Any]]:
    """Read the immutable v1 JSONL export (sample_id/text-derived graph only)."""
    export_root = Path(config["graph"]["v1_export_root"])
    manifest = build_report["manifests"][view]
    jsonl = export_root / manifest["graph_build_id"] / f"{view}.jsonl"
    return list(read_export(jsonl))


# --------------------------------------------------------------------------- #
# frozen contextual BERT-tiny encoder
# --------------------------------------------------------------------------- #
class FrozenBertContext:
    """Frozen BERT-tiny encoder producing per-node contextual vectors.

    transformers v5 cannot load this 2021 repo's tokenizer (vocab.txt only),
    so WordPiece decomposition and weight loading are done directly from the
    HF hub files. The encoder is generic pretrained weights only: no labels,
    no fine-tuning, no validation/test adaptation.
    """

    def __init__(self) -> None:
        from huggingface_hub import hf_hub_download
        from transformers import BertConfig, BertModel
        from graph_model.models.embeddings import _wordpiece_ids

        self._wordpiece_ids = _wordpiece_ids
        vocab_path = hf_hub_download("prajjwal1/bert-tiny", "vocab.txt")
        weights_path = hf_hub_download("prajjwal1/bert-tiny", "pytorch_model.bin")
        with open(vocab_path, "r", encoding="utf-8") as handle:
            pieces = [line.rstrip("\n") for line in handle]
        self.wordpiece_vocab = {piece: index for index, piece in enumerate(pieces)}
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        mapped = {
            key[5:]: value
            for key, value in state.items()
            if key.startswith("bert.")
            and key not in ("bert.embeddings.position_ids",
                            "bert.pooler.dense.weight", "bert.pooler.dense.bias")
        }
        config = BertConfig(
            vocab_size=len(pieces), hidden_size=BERT_DIM, num_hidden_layers=2,
            num_attention_heads=2, intermediate_size=512,
            max_position_embeddings=512,
        )
        self.model = BertModel(config, add_pooling_layer=False)
        self.model.load_state_dict(mapped, strict=True)
        self.model.eval()

    @torch.no_grad()
    def encode_record(self, record: dict[str, Any]) -> torch.Tensor:
        """Return (n_nodes, 128) contextual vectors in original node order."""
        nodes = list(record["nodes"])
        order = sorted(range(len(nodes)),
                       key=lambda index: int(nodes[index].get("position", index)))
        sequences: list[list[int]] = []
        spans: list[tuple[int, int]] = []
        current: list[int] = [self.wordpiece_vocab.get("[CLS]", 101)]
        for node_index in order:
            pieces = self._wordpiece_ids(
                str(nodes[node_index].get("token", "")), self.wordpiece_vocab,
                self.wordpiece_vocab.get("[UNK]", 100),
            )[:16]
            if len(current) + len(pieces) + 1 > 512:
                break
            start = len(current)
            current.extend(pieces)
            spans.append((start, len(current), node_index))
        current.append(self.wordpiece_vocab.get("[SEP]", 102))
        ids = torch.tensor([current], dtype=torch.long)
        hidden = self.model(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0]
        result = torch.zeros(len(nodes), BERT_DIM, dtype=torch.float32)
        for start, end, node_index in spans:
            result[node_index] = hidden[start:end].mean(dim=0).float()
        return result


# --------------------------------------------------------------------------- #
# graph modifications
# --------------------------------------------------------------------------- #
def _base_relation(edge: dict[str, Any], view: str, cfg: dict[str, Any]) -> tuple[str, str]:
    if view == "syntactic":
        distance = int(edge.get("distance", 0) or 0)
        kind = (
            "long_distance"
            if distance >= int(cfg["v2_graph"]["long_distance_min"])
            else "dependency"
        )
        return kind, str(edge.get("dependency", "") or "")
    return "cooccurrence", ""


def _reverse_kind(kind: str) -> str:
    if kind in {"dependency", "long_distance"}:
        return "reverse_" + kind
    return kind


def _extra_edges(
    record: dict[str, Any], graph_mod: str, cfg: dict[str, Any],
    semantic_table: torch.Tensor | None,
) -> list[dict[str, Any]]:
    """Only the ADDITIONAL edges introduced by a graph modification."""
    if graph_mod == "base":
        return []
    nodes = record["nodes"]
    n_nodes = len(nodes)
    positions = [int(node.get("position", index)) for index, node in enumerate(nodes)]
    existing = {(int(edge["source"]), int(edge["target"])) for edge in record["edges"]}
    existing |= {(target, source) for source, target in existing}
    extras: list[dict[str, Any]] = []
    cap = int(cfg["graph"]["max_edges_per_graph"])

    if graph_mod == "position":
        window = int(cfg["v2_graph"]["position_window"])
        for left in range(n_nodes):
            for right in range(left + 1, n_nodes):
                distance = positions[right] - positions[left]
                if 0 < distance <= window:
                    extras.append({
                        "source": left, "target": right, "weight": 1.0,
                        "distance": distance, "relation_kind": "position",
                        "dependency": "", EXTRA_MARKER: True,
                    })

    elif graph_mod == "longdist":
        threshold = int(cfg["v2_graph"]["long_distance_min"])
        for left in range(n_nodes):
            for right in range(left + 1, n_nodes):
                distance = positions[right] - positions[left]
                if distance >= threshold and (left, right) not in existing:
                    extras.append({
                        "source": left, "target": right,
                        "weight": 1.0 / float(distance), "distance": distance,
                        "relation_kind": "long_distance", "dependency": "",
                        EXTRA_MARKER: True,
                    })

    elif graph_mod == "relspecific":
        # Relation-specific edges: connect tokens that share the same
        # dependency label inside a sentence (e.g. all 'det' dependents).
        groups: dict[tuple[int, str], list[int]] = {}
        for edge in record["edges"]:
            label = str(edge.get("dependency", "") or "")
            if not label:
                continue
            sentence = int(nodes[int(edge["target"])].get("sentence_index", 0))
            groups.setdefault((sentence, label), []).append(int(edge["target"]))
        max_specific = 32
        for (_, label), members in sorted(groups.items()):
            unique = list(dict.fromkeys(members))[:max_specific]
            for offset, left in enumerate(unique):
                for right in unique[offset + 1:]:
                    if (left, right) in existing:
                        continue
                    extras.append({
                        "source": left, "target": right, "weight": 1.0,
                        "distance": abs(positions[left] - positions[right]),
                        "relation_kind": "relation_specific", "dependency": label,
                        EXTRA_MARKER: True,
                    })

    elif graph_mod == "semantic" and semantic_table is not None:
        threshold = float(cfg["v2_graph"]["semantic_threshold"])
        limit = int(cfg["v2_graph"]["semantic_max_edges"])
        normalized = torch.nn.functional.normalize(semantic_table, dim=1)
        similarity = normalized @ normalized.T
        pairs = torch.triu_indices(n_nodes, n_nodes, offset=1)
        order = torch.argsort(similarity[pairs[0], pairs[1]], descending=True)
        added = 0
        for index in order.tolist():
            if added >= limit:
                break
            left, right = int(pairs[0][index]), int(pairs[1][index])
            score = float(similarity[left, right])
            if score < threshold:
                break
            if (left, right) in existing:
                continue
            extras.append({
                "source": left, "target": right, "weight": score,
                "distance": abs(positions[left] - positions[right]),
                "relation_kind": "semantic", "dependency": "", EXTRA_MARKER: True,
            })
            added += 1
    return extras[:cap]


def fit_relation_vocab(
    records: list[dict[str, Any]], view: str, graph_mod: str,
    cfg: dict[str, Any],
) -> dict[tuple[str, str], int]:
    keys: set[tuple[str, str]] = {(SELF_LOOP_KIND, "")}
    for record in records:
        fast_validate_record(record, view)
        for edge in record["edges"]:
            kind, label = _base_relation(edge, view, cfg)
            keys.add((kind, label))
            keys.add((_reverse_kind(kind), label))
        for edge in _extra_edges(record, graph_mod, cfg, None):
            kind, label = str(edge["relation_kind"]), str(edge.get("dependency", ""))
            keys.add((kind, label))
            keys.add((_reverse_kind(kind), label))
    return {key: index + 1 for index, key in enumerate(sorted(keys))}


def record_to_v2_data(
    record: dict[str, Any], *, view: str, graph_mod: str,
    cfg: dict[str, Any], vocabulary: TokenVocabulary,
    pos_vocab: dict[str, int], relation_vocab: dict[tuple[str, str], int],
    contextual: torch.Tensor | None, semantic_table: torch.Tensor | None,
) -> Data | None:
    fast_validate_record(record, view)
    nodes = record["nodes"]
    n_nodes = len(nodes)
    if n_nodes == 0:
        return None

    token_ids = [vocabulary.encode(node.get("token", "")) for node in nodes]
    bucket_count = int(cfg["model"]["bucket_count"])
    bucket_ids = [
        min(int(node.get("position", index)) // 4, bucket_count - 1)
        for index, node in enumerate(nodes)
    ]
    pos_ids = [
        int(pos_vocab.get(str(node.get("pos", "")), 0))
        if view == "syntactic" else 0
        for node in nodes
    ]

    degree = np.zeros(n_nodes, dtype=np.float32)
    incident_weight = np.zeros(n_nodes, dtype=np.float32)
    incident_distance = np.zeros(n_nodes, dtype=np.float32)
    incident_count = np.zeros(n_nodes, dtype=np.float32)
    for edge in record["edges"]:
        source, target = int(edge["source"]), int(edge["target"])
        for node_index in (source, target):
            degree[node_index] += 1.0
            incident_weight[node_index] += float(edge.get("weight", 1.0))
            incident_distance[node_index] += float(edge.get("distance", 1))
            incident_count[node_index] += 1.0

    max_position = max(float(max(int(n.get("position", i)) for i, n in enumerate(nodes))), 1.0)
    max_degree = max(float(degree.max()), 1.0)
    weights = [float(edge.get("weight", 1.0)) for edge in record["edges"]]
    distances = [float(edge.get("distance", 1)) for edge in record["edges"]]
    max_weight = max(weights or [1.0])
    max_distance = max(distances or [1.0])
    numeric = np.stack([
        np.asarray([1.0 if n.get("is_stopword") else 0.0 for n in nodes], dtype=np.float32),
        np.asarray([1.0 if n.get("node_type") == "punctuation" else 0.0 for n in nodes], dtype=np.float32),
        np.asarray([float(n.get("position", i)) / max_position for i, n in enumerate(nodes)], dtype=np.float32),
        degree / max_degree,
        incident_weight / np.maximum(incident_count, 1.0) / max_weight,
        incident_distance / np.maximum(incident_count, 1.0) / max_distance,
    ], axis=1).astype(np.float32)

    extras = _extra_edges(record, graph_mod, cfg, semantic_table)
    all_edges = list(record["edges"]) + extras
    sources: list[int] = []
    targets: list[int] = []
    attributes: list[list[float]] = []
    rel_ids: list[int] = []
    relation_ids: list[int] = []
    bi_src: list[int] = []
    bi_dst: list[int] = []
    bi_rel: list[int] = []
    for edge in all_edges:
        source, target = int(edge["source"]), int(edge["target"])
        if source == target or not (0 <= source < n_nodes and 0 <= target < n_nodes):
            continue
        is_extra = bool(edge.get(EXTRA_MARKER, False))
        kind, label = (
            (str(edge["relation_kind"]), str(edge.get("dependency", "") or ""))
            if is_extra else _base_relation(edge, view, cfg)
        )
        relation_id = relation_vocab.get((kind, label), 0)
        reverse_id = relation_vocab.get((_reverse_kind(kind), label), relation_id)
        undirected = (
            not is_extra and view == "lexical" and not edge.get("directed", True)
        )
        pairs = [(source, target), (target, source)] if undirected else [(source, target)]
        for left, right in pairs:
            sources.append(left)
            targets.append(right)
            relation_ids.append(relation_id)
            bi_src.append(left)
            bi_dst.append(right)
            bi_rel.append(relation_id)
            if not undirected:
                # R-GCN sees the explicit reverse arc with its own relation.
                bi_src.append(right)
                bi_dst.append(left)
                bi_rel.append(reverse_id)
            attributes.append([
                float(edge.get("weight", 1.0)) / max_weight,
                float(edge.get("distance", 1)) / max_distance,
                float(relation_id),
            ])
            rel_ids.append(
                int(pos_vocab.get("__dep__" + label, 0))
                if view == "syntactic" and label else 0
            )

    edge_index = (torch.tensor([sources, targets], dtype=torch.long)
                  if sources else torch.empty((2, 0), dtype=torch.long))
    edge_attr = (torch.tensor(attributes, dtype=torch.float32)
                 if attributes else torch.empty((0, 3), dtype=torch.float32))
    self_loop_id = relation_vocab.get((SELF_LOOP_KIND, ""), 0)
    bi_src.extend(range(n_nodes))
    bi_dst.extend(range(n_nodes))
    bi_rel.extend([self_loop_id] * n_nodes)
    data = Data(
        x=torch.from_numpy(numeric).contiguous(),
        token_ids=torch.tensor(token_ids, dtype=torch.long),
        pos_ids=torch.tensor(pos_ids, dtype=torch.long),
        bucket_ids=torch.tensor(bucket_ids, dtype=torch.long),
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_rel=torch.tensor(rel_ids, dtype=torch.long),
        edge_type=torch.tensor(relation_ids, dtype=torch.long),
        edge_index_bi=torch.tensor([bi_src, bi_dst], dtype=torch.long),
        edge_type_bi=torch.tensor(bi_rel, dtype=torch.long),
        context=(contextual.detach().cpu().float() if contextual is not None
                 else torch.zeros(n_nodes, BERT_DIM, dtype=torch.float32)),
        sample_id=str(record["sample_id"]),  # alignment key only; never a model input
        num_nodes=n_nodes,
    )
    return data


# --------------------------------------------------------------------------- #
# bundle preparation / IO
# --------------------------------------------------------------------------- #
def bundle_path(config: dict[str, Any], track: str, view: str,
                graph_mod: str = "base") -> Path:
    return Path(config["graph"]["bundle_root"]) / graph_mod / track / f"{view}.pt"


def save_bundle(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))
    return path


def load_bundle(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"v2 bundle not found: {path}; run --stage prepare")
    return torch.load(str(path), map_location="cpu", weights_only=False)


def prepare_bundles(
    config: dict[str, Any], graph_mods: tuple[str, ...] = GRAPH_MODS,
    *, with_context: bool = True,
) -> dict[str, Any]:
    """Fit train-only vocabularies and write one bundle per track/view/mod."""
    frame = load_dataset(config)
    cohorts = build_all_cohorts(config, frame)
    build_report = json.loads(
        Path(config["graph"]["v1_build_report"]).read_text(encoding="utf-8")
    )
    all_records: dict[str, list[dict[str, Any]]] = {
        view: read_view_records_v2(config, build_report, view)
        for view in config["graph"]["views"]
    }
    root = Path(config["graph"]["bundle_root"])
    root.mkdir(parents=True, exist_ok=True)
    context_path = root / "bert_context_global.pt"
    context_cache: dict[str, torch.Tensor] = {}
    if with_context and context_path.exists():
        context_cache = torch.load(str(context_path), map_location="cpu", weights_only=False)
    encoder = FrozenBertContext() if with_context else None
    report: dict[str, Any] = {}

    for view, records in all_records.items():
        for record in records:
            sample_id = str(record["sample_id"])
            cache_key = f"{sample_id}|{view}"
            if with_context and cache_key not in context_cache:
                context_cache[cache_key] = encoder.encode_record(record)
    if with_context:
        torch.save(context_cache, str(context_path))
        print(f"[prepare] cached contextual vectors for {len(context_cache)} graphs")

    for track, cohort in cohorts.items():
        split = group_disjoint_split(cohort, config)
        train_ids = set(split["train_ids"])
        for view, records in all_records.items():
            train_records = [record for record in records
                             if str(record["sample_id"]) in train_ids]
            vocabulary = TokenVocabulary.fit(
                train_records,
                min_count=int(config["model"]["vocabulary"]["min_count"]),
                max_size=int(config["model"]["vocabulary"]["max_size"]),
            )
            pos_vocab: dict[str, int] = {}
            if view == "syntactic":
                tags = sorted({str(node.get("pos", "")) for record in train_records
                               for node in record["nodes"] if node.get("pos")})
                pos_vocab = {tag: index + 1 for index, tag in enumerate(tags)}
                labels = sorted({str(edge.get("dependency", "")) for record in train_records
                                 for edge in record["edges"] if edge.get("dependency")})
                for label in labels:
                    pos_vocab["__dep__" + label] = len(pos_vocab) + 1

            for graph_mod in graph_mods:
                relation_vocab = fit_relation_vocab(train_records, view, graph_mod, config)
                graphs: dict[str, Data] = {}
                empty_ids: list[str] = []
                cohort_ids = set(cohort.sample_ids)
                for record in records:
                    sample_id = str(record["sample_id"])
                    if sample_id not in cohort_ids:
                        continue
                    context = context_cache.get(f"{sample_id}|{view}") if with_context else None
                    data = record_to_v2_data(
                        record, view=view, graph_mod=graph_mod, cfg=config,
                        vocabulary=vocabulary, pos_vocab=pos_vocab,
                        relation_vocab=relation_vocab, contextual=context,
                        semantic_table=(context if graph_mod == "semantic" else None),
                    )
                    if data is None:
                        empty_ids.append(sample_id)
                    else:
                        graphs[sample_id] = data
                payload = {
                    "format_version": "2.0.0",
                    "track": track, "view": view, "graph_mod": graph_mod,
                    "dataset_sha256": config["dataset"]["sha256"],
                    "vocabulary_size": vocabulary.size,
                    "vocabulary_sha256": vocabulary.sha256,
                    "vocabulary_tokens": [
                        token for token, _ in sorted(
                            vocabulary.token_to_index.items(), key=lambda item: item[1]
                        )
                    ],
                    "pos_vocab_size": len(pos_vocab) + 1,
                    "relation_vocab": {
                        f"{key[0]}::{key[1]}": int(value)
                        for key, value in relation_vocab.items()
                    },
                    "num_relations": len(relation_vocab) + 1,
                    "numeric_features": list(config["model"]["numeric_features"]),
                    "train_ids": split["train_ids"],
                    "validation_ids": split["validation_ids"],
                    "train_class_counts": split["train_class_counts"],
                    "validation_class_counts": split["validation_class_counts"],
                    "empty_graphs": empty_ids,
                    "graphs": graphs,
                }
                path = bundle_path(config, track, view, graph_mod)
                save_bundle(path, payload)
                key = f"{track}|{view}|{graph_mod}"
                report[key] = {
                    "path": str(path), "n_graphs": len(graphs),
                    "vocabulary_size": vocabulary.size,
                    "pos_vocab_size": len(pos_vocab) + 1,
                    "num_relations": len(relation_vocab) + 1,
                    "mean_nodes": round(float(np.mean([g.num_nodes for g in graphs.values()])), 2),
                    "mean_edges": round(float(np.mean([g.edge_index.size(1) for g in graphs.values()])), 2),
                }
                print(f"[prepare] {key}: graphs={len(graphs)} "
                      f"relations={len(relation_vocab)+1} "
                      f"nodes={report[key]['mean_nodes']} "
                      f"edges={report[key]['mean_edges']}", flush=True)
    manifest = Path(config["output"]["manifests"]) / "v2_preparation.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
