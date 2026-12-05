"""GNN v2 model zoo: R-GCN, GATv2, GraphSAGE, four graph poolings.

All operators are CPU-only. The classification head is identical across every
pooling comparison so differences are attributable to the pooling operator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv, GATv2Conv, GCNConv, RGCNConv, SAGEConv, Set2Set,
    global_max_pool, global_mean_pool,
)
from torch_geometric.utils import softmax as pyg_softmax

from graph_model.models.classification_head import BinaryMLPHead
from graph_model.models.embeddings import embedding_matrix

ARCHITECTURES = ("gcn", "sage", "gat", "gatv2", "rgcn")
POOLINGS = ("mean", "max", "attn", "set2set")


# --------------------------------------------------------------------------- #
# node representations
# --------------------------------------------------------------------------- #
class NodeEncoder(nn.Module):
    """Learnable projection over label-free node inputs.

    Inputs: token identity (learned or frozen BERT-tiny WordPiece means),
    frozen BERT-tiny contextual vector, numeric statistics, POS tag, absolute
    position bucket and dependency-label embedding aggregated at head tokens.
    Every vocabulary is fitted on training rows only.
    """

    def __init__(
        self,
        *,
        vocabulary_size: int,
        numeric_count: int,
        hidden_dim: int,
        embedding_source: str = "learned",
        pretrained_embeddings: torch.Tensor | None = None,
        embedding_dim: int = 32,
        bert_dim: int = 128,
        context_enabled: bool = False,
        pos_vocab_size: int = 1,
        pos_enabled: bool = True,
        pos_dim: int = 8,
        rel_vocab_size: int = 1,
        rel_dim: int = 8,
        rel_enabled: bool = False,
        position_enabled: bool = False,
        bucket_count: int = 16,
        position_dim: int = 8,
    ) -> None:
        super().__init__()
        if embedding_source == "learned":
            self.token_embedding = nn.Embedding(
                vocabulary_size, embedding_dim, padding_idx=0
            )
        elif embedding_source == "bert_tiny":
            if pretrained_embeddings is None:
                raise ValueError("bert_tiny requires a frozen embedding matrix")
            self.token_embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings, freeze=True, padding_idx=0
            )
        else:
            raise ValueError(f"unknown embedding_source {embedding_source!r}")
        self.context_enabled = bool(context_enabled)
        self.pos_embedding = (
            nn.Embedding(pos_vocab_size, pos_dim, padding_idx=0)
            if pos_enabled and pos_vocab_size > 1 else None
        )
        self.rel_embedding = (
            nn.Embedding(rel_vocab_size, rel_dim, padding_idx=0)
            if rel_enabled and rel_vocab_size > 1 else None
        )
        self.position_embedding = (
            nn.Embedding(bucket_count + 1, position_dim, padding_idx=0)
            if position_enabled else None
        )
        dimensions = [embedding_dim, numeric_count]
        if self.context_enabled:
            dimensions.append(bert_dim)
        if self.pos_embedding is not None:
            dimensions.append(pos_dim)
        if self.rel_embedding is not None:
            dimensions.append(rel_dim)
        if self.position_embedding is not None:
            dimensions.append(position_dim)
        self.projection = nn.Linear(sum(dimensions), hidden_dim)

    def forward(self, data: Any) -> torch.Tensor:
        pieces: list[torch.Tensor] = [
            self.token_embedding(data.token_ids),
            data.x,
        ]
        if self.context_enabled:
            pieces.append(data.context)
        if self.pos_embedding is not None:
            pieces.append(self.pos_embedding(data.pos_ids))
        if self.position_embedding is not None:
            pieces.append(self.position_embedding(data.bucket_ids.clamp(max=self.position_embedding.num_embeddings - 1)))
        if self.rel_embedding is not None:
            rel_vectors = self.rel_embedding(data.edge_rel)
            heads = data.edge_index[0]
            n_nodes = data.x.size(0)
            aggregated = torch.zeros(
                n_nodes, rel_vectors.size(1), dtype=rel_vectors.dtype,
                device=rel_vectors.device,
            ).index_add_(0, heads, rel_vectors)
            counts = torch.zeros(n_nodes, 1, dtype=rel_vectors.dtype, device=rel_vectors.device)
            counts.index_add_(
                0, heads, torch.ones(heads.size(0), 1, dtype=rel_vectors.dtype,
                                     device=rel_vectors.device)
            )
            pieces.append(aggregated / counts.clamp_min(1.0))
        return self.projection(torch.cat(pieces, dim=1))


# --------------------------------------------------------------------------- #
# graph convolutions
# --------------------------------------------------------------------------- #
class ConvStack(nn.Module):
    def __init__(
        self,
        *,
        architecture: str,
        hidden_dim: int,
        layers: int,
        dropout: float,
        heads: int = 2,
        num_relations: int = 1,
        num_bases: int = 8,
        residual: bool = True,
        layer_norm: bool = True,
        use_edge_attr: bool = False,
        edge_attr_dim: int = 3,
    ) -> None:
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"unknown architecture {architecture!r}")
        self.architecture = architecture
        self.residual = bool(residual)
        self.convolutions = nn.ModuleList()
        for layer_index in range(layers):
            if architecture == "rgcn":
                conv = RGCNConv(
                    hidden_dim, hidden_dim, num_relations=num_relations,
                    num_bases=min(num_bases, num_relations),
                    root_weight=True, bias=True,
                )
            elif architecture == "gat":
                conv = GATConv(
                    hidden_dim, hidden_dim, heads=heads, concat=False,
                    dropout=dropout,
                    edge_dim=edge_attr_dim if use_edge_attr else None,
                )
            elif architecture == "gatv2":
                conv = GATv2Conv(
                    hidden_dim, hidden_dim, heads=heads, concat=False,
                    dropout=dropout,
                    edge_dim=edge_attr_dim if use_edge_attr else None,
                )
            elif architecture == "sage":
                # aggregator chosen at runtime by the experiment spec
                conv = SAGEConv(hidden_dim, hidden_dim, aggr="mean")
            else:
                conv = GCNConv(hidden_dim, hidden_dim)
            self.convolutions.append(conv)
        self.normalizations = (
            nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
            if layer_norm else nn.ModuleList([nn.Identity() for _ in range(layers)])
        )
        self.dropout = nn.Dropout(dropout)

    def set_sage_aggregator(self, aggregator: str) -> None:
        if self.architecture != "sage":
            return
        # PyG 2.6 dropped the legacy 'pool' aggregator; 'sum' is the supported
        # third aggregator used by the v2 experiment grid.
        if aggregator not in {"mean", "max", "sum"}:
            raise ValueError(f"unknown GraphSAGE aggregator {aggregator!r}")
        # PyG SAGEConv caches the aggregation module at construction time;
        # changing only the `aggr` string leaves the behaviour unchanged.
        from torch_geometric.nn.resolver import aggregation_resolver

        for conv in self.convolutions:
            conv.aggr = aggregator
            conv.aggr_module = aggregation_resolver(aggregator)

    def forward(self, x: torch.Tensor, data: Any) -> torch.Tensor:
        for index, (conv, norm) in enumerate(zip(self.convolutions, self.normalizations)):
            residual = x
            if self.architecture == "rgcn":
                updated = conv(x, data.edge_index_bi, data.edge_type_bi)
            elif self.architecture in {"gat", "gatv2"}:
                if getattr(conv, "edge_dim", None) is not None:
                    updated = conv(x, data.edge_index, edge_attr=data.edge_attr)
                else:
                    updated = conv(x, data.edge_index)
            elif self.architecture == "sage":
                updated = conv(x, data.edge_index)
            else:
                weight = data.edge_attr[:, 0] if data.edge_attr.size(1) else None
                updated = conv(x, data.edge_index, edge_weight=weight)
            x = norm(updated)
            x = F.relu(x)
            x = self.dropout(x)
            if self.residual and index > 0:
                x = x + residual
        return x


# --------------------------------------------------------------------------- #
# graph pooling
# --------------------------------------------------------------------------- #
class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if x.size(0) == 0:
            return x[:0]
        weights = pyg_softmax(self.gate(x), batch)
        return _weighted_sum(x, weights, batch)


def _weighted_sum(x: torch.Tensor, weights: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    n_graphs = int(batch.max().item()) + 1
    return torch.zeros(
        n_graphs, x.size(1), dtype=x.dtype, device=x.device
    ).index_add_(0, batch, x * weights)


class Pooling(nn.Module):
    def __init__(self, pooling: str, hidden_dim: int, processing_steps: int = 3) -> None:
        super().__init__()
        self.pooling = pooling
        if pooling == "attn":
            self.module: nn.Module | None = AttentionPooling(hidden_dim)
        elif pooling == "set2set":
            self.module = nn.Sequential(
                Set2Set(hidden_dim, processing_steps=processing_steps),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
        else:
            self.module = None

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            return global_mean_pool(x, batch)
        if self.pooling == "max":
            return global_max_pool(x, batch)
        if self.pooling == "attn":
            return self.module(x, batch)  # type: ignore[misc]
        set2set, projection = self.module  # type: ignore[misc]
        return projection(set2set(x, batch))


# --------------------------------------------------------------------------- #
# unified classifier
# --------------------------------------------------------------------------- #
class V2GraphClassifier(nn.Module):
    def __init__(
        self,
        *,
        bundle: dict[str, Any],
        config: dict[str, Any],
        architecture: str,
        embedding_source: str = "learned",
        pooling: str | None = None,
        hidden_dim: int | None = None,
        layers: int | None = None,
        heads: int | None = None,
        dropout: float | None = None,
        residual: bool | None = None,
        layer_norm: bool | None = None,
        context_enabled: bool = False,
        rel_enabled: bool = False,
        position_enabled: bool = False,
        pos_enabled: bool = True,
        sage_aggregator: str = "mean",
        use_edge_attr: bool = False,
    ) -> None:
        super().__init__()
        model_cfg = config["model"]
        hidden = int(hidden_dim or model_cfg["hidden_dim"])
        embedding_dim = int(model_cfg["embedding_dim"])
        pretrained: torch.Tensor | None = None
        if embedding_source == "bert_tiny":
            embedding_dim = int(model_cfg["bert_dim"])
            tokens = [""] + list(bundle["vocabulary_tokens"])
            if len(tokens) != int(bundle["vocabulary_size"]):
                raise ValueError("vocabulary token order does not match vocabulary size")
            cache_key = str(bundle["vocabulary_sha256"])
            pretrained = embedding_matrix(
                tokens=tokens, embedding_dim=embedding_dim, source="bert_tiny",
                cache_dir=Path(config["graph"]["bundle_root"]) / "bert_static",
                cache_key=cache_key,
            )
        self.encoder = NodeEncoder(
            vocabulary_size=int(bundle["vocabulary_size"]),
            numeric_count=len(bundle["numeric_features"]),
            hidden_dim=hidden,
            embedding_source=embedding_source,
            pretrained_embeddings=pretrained,
            embedding_dim=embedding_dim,
            bert_dim=int(model_cfg["bert_dim"]),
            context_enabled=context_enabled,
            pos_vocab_size=int(bundle["pos_vocab_size"]),
            pos_enabled=bool(pos_enabled),
            pos_dim=int(model_cfg["pos_embedding_dim"]),
            rel_vocab_size=int(bundle["pos_vocab_size"]),
            rel_dim=int(model_cfg["rel_embedding_dim"]),
            rel_enabled=rel_enabled,
            position_enabled=position_enabled,
            bucket_count=int(model_cfg["bucket_count"]),
        )
        self.convolutions = ConvStack(
            architecture=architecture,
            hidden_dim=hidden,
            layers=int(layers or model_cfg["layers"]),
            dropout=float(dropout if dropout is not None else model_cfg["dropout"]),
            heads=int(heads or model_cfg["gat_heads"]),
            num_relations=int(bundle["num_relations"]),
            num_bases=int(model_cfg["rgcn_bases"]),
            residual=bool(model_cfg["residual"] if residual is None else residual),
            layer_norm=bool(model_cfg["layer_norm"] if layer_norm is None else layer_norm),
            use_edge_attr=bool(use_edge_attr),
        )
        self.convolutions.set_sage_aggregator(sage_aggregator)
        self.pool = Pooling(str(pooling or model_cfg["default_pooling"]), hidden)
        self.head = BinaryMLPHead(hidden, float(model_cfg["dropout"]))

    def forward(self, data: Any) -> torch.Tensor:
        x = self.encoder(data)
        x = self.convolutions(x, data)
        return self.head(self.pool(x, data.batch))
