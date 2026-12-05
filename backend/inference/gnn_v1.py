"""GNN v1 online inference adapter (no retraining, frozen checkpoints).

For every finalized task/view/seed the adapter:

1. builds one raw-text graph record with the strict graph builder,
2. converts it to a label-free PyG ``Data`` (``feature_mode="aug"``),
3. loads the frozen token / POS vocabularies,
4. loads the frozen checkpoint and rebuilds the architecture from
   ``checkpoint["metadata"]["model_config"]``,
5. runs the CPU forward pass and applies ``sigmoid``.

The family probability is the mean over the required views (``lexical`` and
``syntactic``) and seeds (``42`` and ``43``) for one task.

This module never retrains and never mutates a finalized artifact.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Batch

from backend.inference.artifacts import (  # noqa: E402
    GRAPH_BUILD_REPORT,
    GRAPH_CONFIG,
    REPO_ROOT,
    SEEDS,
    V1_BUNDLES,
    V1_CHECKPOINTS,
    V1_EMBEDDINGS,
    V1_OUTER,
    V1_VOCABULARIES,
    V1_CONFIG,
)
from backend.services.tasks import task_spec
from graph_engine.graph_builder import build_graph
from graph_model.datasets.graph_dataset import record_to_data
from graph_model.datasets.vocabulary import TokenVocabulary
from graph_model.graph_construction.builder import load_graph_config
from graph_model.models.base import build_model
from graph_model.models.embeddings import embedding_matrix, vocabulary_tokens
from graph_model.tracks import load_config as load_v1_config

VIEWS = ("lexical", "syntactic")
STRICT_BUILD_REPORT = GRAPH_BUILD_REPORT


class GNNV1Unavailable(RuntimeError):
    """A frozen v1 artifact for the requested task/view/seed is missing."""


class GNNV1Error(RuntimeError):
    """The v1 online inference pipeline failed for one task/view/seed."""


@dataclass(frozen=True)
class GNNV1Prediction:
    task: str
    view: str
    seed: int
    probability: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "view": self.view,
            "seed": self.seed,
            "probability": self.probability,
        }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _torch_load(path: Path) -> dict[str, Any]:
    return torch.load(str(path), map_location="cpu", weights_only=False)


def _build_model(
    checkpoint: dict[str, Any],
    *,
    bundle: dict[str, Any],
    pretrained: Any,
    config_path: str = "configs/gnn_config.yaml",
) -> Any:
    """Rebuild the frozen v1 architecture from checkpoint metadata overrides."""
    config = load_v1_config(config_path)
    model_cfg = copy.deepcopy(config.get("model") or {})
    overrides = dict(checkpoint.get("metadata", {}).get("model_config") or {})
    for key, value in overrides.items():
        model_cfg[key] = value
    config = copy.deepcopy(config)
    config["model"] = model_cfg

    metadata = dict(checkpoint.get("metadata") or {})
    numeric_features = bundle.get("numeric_features")
    numeric_feature_count = (
        len(numeric_features)
        if isinstance(numeric_features, (list, tuple))
        else int(metadata.get("numeric_feature_count") or 6)
    )
    model_kwargs = {
        "architecture": str(metadata.get("architecture") or "gcn"),
        "vocabulary_size": int(bundle.get("vocabulary_size") or 0),
        "numeric_feature_count": int(numeric_feature_count),
        "pos_vocab_size": int(bundle.get("pos_vocab_size") or metadata.get("pos_vocab_size") or 1),
        "pretrained_embeddings": pretrained,
        "rel_vocab_size": int(bundle.get("rel_vocab_size") or 1),
    }
    return build_model(config, **model_kwargs)


class GNNV1Adapter:
    """Frozen GNN v1 checkpoint -> positive-class probability for one task/view/seed."""

    def __init__(
        self,
        task: str,
        view: str,
        *,
        seed: int = 42,
        config_path: str = "configs/gnn_config.yaml",
        build_report_path: Path | None = None,
    ) -> None:
        spec = task_spec(task)
        self.task = task
        self.view = view
        self.seed = int(seed)
        if self.view not in VIEWS:
            raise ValueError(f"unknown GNN v1 view {self.view!r}; known: {list(VIEWS)}")

        self.checkpoint_path = V1_CHECKPOINTS / f"fusion_v1_{task}_{view}_outer_s{self.seed}.pt"
        self.bundle_path = V1_BUNDLES / task / f"{view}.pt"
        self.vocab_path = V1_VOCABULARIES / f"{task}_{view}_vocab_aug.json"
        self.pos_vocab_path = V1_VOCABULARIES / f"{task}_syntactic_pos_vocab_aug.json"
        self.embedding_cache = V1_EMBEDDINGS
        self.sample_id = ""
        self.config_path = config_path
        self.build_report_path = build_report_path or STRICT_BUILD_REPORT

        for path in (
            self.checkpoint_path, self.bundle_path, self.vocab_path,
            self.build_report_path,
        ):
            if not Path(path).exists():
                raise GNNV1Unavailable(f"missing GNN v1 artifact for {task}/{view}/s{seed}: {path}")

        checkpoint = _torch_load(self.checkpoint_path)
        self.checkpoint = checkpoint
        self.metadata = dict(checkpoint.get("metadata") or {})
        bundle = _torch_load(self.bundle_path)
        self.bundle = bundle

        self.vocabulary = TokenVocabulary.load(self.vocab_path)
        self.pos_to_index: dict[str, int] = {}
        if self.view == "syntactic" and self.pos_vocab_path.exists():
            payload = _load_json(self.pos_vocab_path)
            raw = payload.get("pos_to_index") if isinstance(payload, dict) else None
            if isinstance(raw, dict):
                self.pos_to_index = {str(k): int(v) for k, v in raw.items()}

        embedding_source = str(
            (self.metadata.get("model_config") or {}).get("embedding_source") or "learned"
        )
        pretrained = None
        if embedding_source != "learned":
            pretrained = embedding_matrix(
                tokens=vocabulary_tokens(self.vocab_path),
                embedding_dim=int(
                    (self.metadata.get("model_config") or {}).get("embedding_dim") or 128
                ),
                source="bert_tiny",
                cache_dir=self.embedding_cache,
                cache_key=str(
                    bundle.get("vocabulary_sha256") or self.metadata.get("vocabulary_sha256")
                ),
            )

        self.model = _build_model(checkpoint, bundle=bundle, pretrained=pretrained, config_path=config_path)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = torch.device("cpu")

    @torch.no_grad()
    def probability(self, text: str) -> float:
        build_report = _load_json(Path(self.build_report_path))
        manifest = build_report["manifests"][self.view]
        graph_cfg = load_graph_config(GRAPH_CONFIG)
        view_config = dict(graph_cfg["views"][self.view])
        view_config["shared_max_nodes"] = int(graph_cfg["shared"]["max_nodes"])
        record = build_graph(
            self.view,
            sample_id=self.sample_id,
            text=str(text),
            graph_build_id=str(manifest["graph_build_id"]),
            config_id=str(manifest["config_id"]),
            view_config=view_config,
            graph_spec_version=str(manifest["graph_spec_version"]),
        )
        data = record_to_data(
            record,
            self.vocabulary,
            view=self.view,
            feature_mode="aug",
            pos_to_index=self.pos_to_index or None,
        )
        if data is None:
            raise GNNV1Error(f"{self.task}/{self.view}/s{self.seed}: empty graph for the supplied text")
        batch = Batch.from_data_list([data])
        logit = self.model(batch)
        return float(torch.sigmoid(logit).detach().cpu())

    @torch.no_grad()
    def predict(self, text: str) -> GNNV1Prediction:
        self.sample_id = f"inference:{self.task}:{self.view}:s{self.seed}"
        probability = self.probability(str(text))
        return GNNV1Prediction(
            task=self.task, view=self.view, seed=self.seed, probability=probability
        )


def family_probability(
    task: str,
    text: str,
    *,
    adapters: dict[tuple[str, str, int], GNNV1Adapter] | None = None,
) -> float:
    """Mean over views (lexical, syntactic) and seeds (42, 43) of the v1 family."""
    values: list[float] = []
    for view in VIEWS:
        for seed in SEEDS:
            adapter = (adapters or {}).get((task, view, seed))
            if adapter is None:
                adapter = GNNV1Adapter(task, view, seed=seed)
                if adapters is not None:
                    adapters[(task, view, seed)] = adapter
            adapter.task = task
            adapter.view = view
            adapter.seed = seed
            adapter.sample_id = f"inference:{task}:{view}:s{seed}"
            values.append(float(adapter.probability(str(text))))
    return float(sum(values) / len(values))


__all__ = [
    "SEEDS",
    "VIEWS",
    "GNNV1Adapter",
    "GNNV1Error",
    "GNNV1Prediction",
    "GNNV1Unavailable",
    "family_probability",
]
