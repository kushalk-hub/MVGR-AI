"""Configurable single-view graph classifier (token embedding + numeric features).

Pipeline: token_ids + numeric x -> token embedding -> concat -> input projection
-> graph conv layers (GCN / GraphSAGE / GAT) with LayerNorm + ReLU + dropout ->
graph pooling (mean / mean+max / learned attention) -> MLP head -> one logit.

Architectures consume ``edge_index`` as provided: for the syntactic view that is
the directed head->child edge list (no symmetrization). Dependency labels and
edge attributes are retained on every ``Data`` object. GAT can consume them
directly via ``edge_dim``; GCN can use edge weight via ``edge_weight``; SAGEConv
has no edge-attribute path and receives edge information only through the
augmented node features. These limitations are documented in the final report.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax

from graph_model.models.classification_head import BinaryMLPHead

ARCHITECTURES = ("gcn", "sage", "gat")
POOLINGS = ("mean", "mean_max", "attn")
_CONV_TYPES = {"gcn": GCNConv, "sage": SAGEConv, "gat": GATConv}


class AttentionPooling(nn.Module):
    """Learned per-node gate, normalized within each graph in the batch."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        weights = pyg_softmax(self.gate(x), batch)
        return global_add_pool(x * weights, batch)


class MeanMaxPooling(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        return self.projection(pooled)


class GraphClassifier(nn.Module):
    def __init__(
        self,
        *,
        architecture: str,
        vocabulary_size: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        layers: int = 2,
        dropout: float = 0.2,
        numeric_feature_count: int = 4,
        gat_heads: int = 2,
        use_edge_attr: bool = False,
        edge_attr_dim: int = 2,
        pooling: str = "mean",
        pos_vocab_size: int = 1,
        pos_embedding_dim: int = 8,
        pretrained_embeddings: torch.Tensor | None = None,
        use_edge_rel: bool = False,
        rel_vocab_size: int = 1,
        rel_embedding_dim: int = 8,
    ) -> None:
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"unknown architecture {architecture!r}; choose from {ARCHITECTURES}")
        if pooling not in POOLINGS:
            raise ValueError(f"unknown pooling {pooling!r}; choose from {POOLINGS}")
        self.architecture = architecture
        self.pooling = pooling
        # Only GAT has a built-in edge-attribute path; GCN uses edge_weight.
        self.use_edge_attr = bool(use_edge_attr) and architecture == "gat"
        self.use_edge_weight = bool(use_edge_attr) and architecture == "gcn"

        if pretrained_embeddings is not None:
            if tuple(pretrained_embeddings.shape) != (vocabulary_size, embedding_dim):
                raise ValueError("pretrained embedding matrix shape does not match vocabulary")
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings, freeze=True, padding_idx=0
            )
        else:
            self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=0)
        self.pos_embedding = (
            nn.Embedding(pos_vocab_size, pos_embedding_dim, padding_idx=0)
            if pos_vocab_size > 1
            else None
        )
        self.rel_embedding = (
            nn.Embedding(rel_vocab_size, rel_embedding_dim, padding_idx=0)
            if use_edge_rel and rel_vocab_size > 1
            else None
        )
        input_dim = embedding_dim + numeric_feature_count
        if self.pos_embedding is not None:
            input_dim += pos_embedding_dim
        if self.rel_embedding is not None:
            input_dim += rel_embedding_dim
        self.input_projection = nn.Linear(input_dim, hidden_dim)

        self.convolutions = nn.ModuleList()
        self.normalizations = nn.ModuleList()
        for _ in range(layers):
            if architecture == "gat":
                self.convolutions.append(
                    GATConv(
                        hidden_dim,
                        hidden_dim,
                        heads=gat_heads,
                        concat=False,
                        dropout=dropout,
                        edge_dim=edge_attr_dim if self.use_edge_attr else None,
                    )
                )
            else:
                self.convolutions.append(_CONV_TYPES[architecture](hidden_dim, hidden_dim))
            self.normalizations.append(nn.LayerNorm(hidden_dim))

        if pooling == "mean":
            self.pool = None
        elif pooling == "mean_max":
            self.pool = MeanMaxPooling(hidden_dim)
        else:
            self.pool = AttentionPooling(hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.head = BinaryMLPHead(hidden_dim, dropout)

    def forward(self, data: Any) -> torch.Tensor:
        pieces = [self.embedding(data.token_ids), data.x]
        if self.pos_embedding is not None:
            pieces.append(self.pos_embedding(data.pos_ids))
        if self.rel_embedding is not None and data.edge_rel.numel() > 0:
            # Aggregate incident dependency-label embeddings at each head token.
            # Batch concatenates edge_rel across graphs, matching edge_index.
            rel_vectors = self.rel_embedding(data.edge_rel)
            heads = data.edge_index[0]
            n_nodes = data.x.size(0)
            aggregated = torch.zeros(
                n_nodes, rel_vectors.size(1), dtype=rel_vectors.dtype, device=rel_vectors.device
            ).index_add_(0, heads, rel_vectors)
            counts = torch.zeros(n_nodes, 1, dtype=rel_vectors.dtype, device=rel_vectors.device)
            ones = torch.ones(heads.size(0), 1, dtype=rel_vectors.dtype, device=rel_vectors.device)
            counts.index_add_(0, heads, ones)
            pieces.append(aggregated / counts.clamp_min(1.0))
        elif self.rel_embedding is not None:
            pieces.append(torch.zeros(
                data.x.size(0), self.rel_embedding.embedding_dim,
                dtype=data.x.dtype, device=data.x.device,
            ))
        x = self.input_projection(torch.cat(pieces, dim=1))

        edge_weight = None
        if self.use_edge_weight and data.edge_attr.size(1) > 0:
            edge_weight = data.edge_attr[:, 0]
        for convolution, normalization in zip(self.convolutions, self.normalizations):
            if self.use_edge_attr:
                x = convolution(x, data.edge_index, edge_attr=data.edge_attr)
            elif edge_weight is not None:
                x = convolution(x, data.edge_index, edge_weight=edge_weight)
            else:
                x = convolution(x, data.edge_index)
            x = normalization(x)
            x = F.relu(x)
            x = self.dropout(x)

        if self.pool is None:
            pooled = global_mean_pool(x, data.batch)
        else:
            pooled = self.pool(x, data.batch)
        return self.head(pooled)


def build_model(config: dict[str, Any], *, architecture: str, vocabulary_size: int,
                numeric_feature_count: int | None = None,
                pos_vocab_size: int = 1,
                pretrained_embeddings: torch.Tensor | None = None,
                rel_vocab_size: int = 1) -> GraphClassifier:
    model_cfg = config["model"]
    return GraphClassifier(
        architecture=architecture,
        vocabulary_size=vocabulary_size,
        embedding_dim=int(model_cfg["embedding_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        layers=int(model_cfg["layers"]),
        dropout=float(model_cfg["dropout"]),
        numeric_feature_count=(
            len(model_cfg["numeric_features"])
            if numeric_feature_count is None
            else numeric_feature_count
        ),
        gat_heads=int(model_cfg.get("gat_heads", 2)),
        use_edge_attr=bool(model_cfg.get("use_edge_attr", False)),
        pooling=str(model_cfg.get("pooling", "mean")),
        pos_vocab_size=pos_vocab_size,
        pretrained_embeddings=pretrained_embeddings,
        use_edge_rel=bool(model_cfg.get("use_edge_rel", False)),
        rel_vocab_size=rel_vocab_size,
    )
