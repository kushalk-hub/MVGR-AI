"""Fast structural smoke test for GNN v2 (no training, no test data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gnn_v2 import data as v2data  # noqa: E402
from gnn_v2.config import load_config  # noqa: E402
from gnn_v2.models import ARCHITECTURES, POOLINGS, V2GraphClassifier  # noqa: E402
from graph_model.datasets.vocabulary import TokenVocabulary  # noqa: E402
from graph_model.tracks import build_all_cohorts, group_disjoint_split, load_dataset  # noqa: E402

ALLOWED_KEYS = {
    "x", "token_ids", "pos_ids", "bucket_ids", "edge_index", "edge_attr",
    "edge_rel", "edge_type", "edge_index_bi", "edge_type_bi", "context",
    "sample_id", "num_nodes", "batch",
}


def main() -> None:
    config = load_config()
    torch.set_num_threads(2)
    frame = load_dataset(config)
    cohorts = build_all_cohorts(config, frame)
    build_report = json.loads(
        Path(config["graph"]["v1_build_report"]).read_text(encoding="utf-8")
    )
    track = "task1"
    cohort = cohorts[track]
    split = group_disjoint_split(cohort, config)
    train_ids = set(split["train_ids"])
    for view in config["graph"]["views"]:
        records = v2data.read_view_records_v2(config, build_report, view)
        train_records = [r for r in records if str(r["sample_id"]) in train_ids][:120]
        vocabulary = TokenVocabulary.fit(train_records, min_count=1, max_size=5000)
        pos_tags = sorted({str(node.get("pos", "")) for record in train_records
                           for node in record["nodes"] if node.get("pos")})
        pos_vocab = {tag: index + 1 for index, tag in enumerate(pos_tags)} if view == "syntactic" else {}
        for graph_mod in v2data.GRAPH_MODS:
            relation_vocab = v2data.fit_relation_vocab(train_records, view, graph_mod, config)
            graphs = []
            for record in train_records[:3]:
                graph = v2data.record_to_v2_data(
                    record, view=view, graph_mod=graph_mod, cfg=config,
                    vocabulary=vocabulary, pos_vocab=pos_vocab,
                    relation_vocab=relation_vocab, contextual=None,
                    semantic_table=None,
                )
                assert graph is not None
                assert set(graph.keys()) <= ALLOWED_KEYS, set(graph.keys()) - ALLOWED_KEYS
                assert "y" not in graph.keys() and "label" not in graph.keys()
                assert graph.edge_index_bi.size(1) >= graph.edge_index.size(1)
                assert graph.edge_index_bi.size(1) >= graph.num_nodes  # self loops
                assert graph.edge_type_bi.size(0) == graph.edge_index_bi.size(1)
                graphs.append(graph)
            batch = Batch.from_data_list(graphs)
            bundle = {
                "vocabulary_size": vocabulary.size,
                "vocabulary_tokens": [""] + [t for t, _ in sorted(
                    vocabulary.token_to_index.items(), key=lambda item: item[1]
                )],
                "vocabulary_sha256": vocabulary.sha256,
                "pos_vocab_size": len(pos_vocab) + 1,
                "num_relations": len(relation_vocab) + 1,
                "numeric_features": config["model"]["numeric_features"],
                "track": track, "view": view, "graph_mod": graph_mod,
            }
            for architecture in ARCHITECTURES:
                model = V2GraphClassifier(
                    bundle=bundle, config=config, architecture=architecture,
                    embedding_source="learned", hidden_dim=16, layers=2,
                )
                model.eval()
                with torch.no_grad():
                    logits = model(batch)
                assert logits.shape == (len(graphs),), (architecture, logits.shape)
            for pooling in POOLINGS:
                model = V2GraphClassifier(
                    bundle=bundle, config=config, architecture="gcn",
                    embedding_source="learned", pooling=pooling, hidden_dim=16,
                )
                with torch.no_grad():
                    assert model(batch).shape == (len(graphs),), pooling
            print(f"[smoke] OK {view:9s} {graph_mod:12s} relations={len(relation_vocab)+1} "
                  f"nodes={[g.num_nodes for g in graphs]} "
                  f"edges={[g.edge_index.size(1) for g in graphs]}", flush=True)
    print("SMOKE_TEST_OK")


if __name__ == "__main__":
    main()
