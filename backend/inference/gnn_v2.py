"""GNN v2 online inference adapter (no retraining, frozen checkpoints).

For every finalized task/view/seed the adapter:

1. builds one raw-text graph record with the strict graph builder,
2. converts it through ``gnn_v2.data.record_to_v2_data`` with the *frozen*
   ``base`` graph modification,
3. reconstructs the bundle vocabulary from ``vocabulary_tokens`` while
   preserving the recorded ``vocabulary_sha256``,
4. normalises the ``"kind::label"`` relation-vocabulary keys to tuple keys,
5. builds the ``V2GraphClassifier`` from ``checkpoint["metadata"]["model_kwargs"]``
   with the ``bundle_root`` override pointing at the frozen BERT static cache,
6. runs the CPU forward pass and applies ``sigmoid``.

The family probability is the mean over the required views (``lexical`` and
``syntactic``) and seeds (``42`` and ``43``) for one task.

This module never retrains and never mutates a finalized artifact.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Batch

_V2_ROOT = Path(__file__).resolve().parents[2] / "mvgr-ai-gnn-v2"
if str(_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(_V2_ROOT))

from backend.inference.artifacts import (  # noqa: E402
    GRAPH_BUILD_REPORT,
    GENERATED,
    SEEDS,
    V2_BUNDLES,
    V2_CHECKPOINTS,
    V2_STATIC,
)
from backend.services.tasks import task_spec  # noqa: E402
from gnn_v2.config import load_config as load_v2_config  # noqa: E402
from gnn_v2.data import record_to_v2_data  # noqa: E402
from gnn_v2.models import V2GraphClassifier  # noqa: E402

VIEWS = ("lexical", "syntactic")
GRAPH_MOD = "base"
STRICT_BUILD_REPORT = GRAPH_BUILD_REPORT


class GNNV2Unavailable(RuntimeError):
    """A frozen v2 artifact for the requested task/view/seed is missing."""


class GNNV2Error(RuntimeError):
    """The GNN v2 online inference pipeline failed for one task/view/seed."""


@dataclass(frozen=True)
class GNNV2Prediction:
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
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))


def _torch_load(path: Path) -> dict[str, Any]:
    return torch.load(str(path), map_location="cpu", weights_only=False)


def _build_relation_vocab(bundle: dict[str, Any]) -> dict[tuple[str, str], int]:
    raw = bundle.get("relation_vocab") or {}
    if not isinstance(raw, dict):
        raise GNNV2Error("v2 bundle relation_vocab is not a mapping")
    relations: dict[tuple[str, str], int] = {}
    for key, value in raw.items():
        kind, _, label = str(key).partition("::")
        relations[(kind, label)] = int(value)
    return relations


def _vocabulary_from_bundle(bundle: dict[str, Any]):
    tokens: list[str] = [""] + [str(token) for token in (bundle.get("vocabulary_tokens") or [])]
    token_to_index = {tokens[index]: index for index in range(1, len(tokens))}
    from graph_model.datasets.vocabulary import TokenVocabulary

    vocabulary = TokenVocabulary(
        token_to_index=token_to_index,
        min_count=2,
        max_size=20000,
    )
    if vocabulary.sha256 != str(bundle.get("vocabulary_sha256") or ""):
        raise GNNV2Error("reconstructed v2 vocabulary sha256 does not match the recorded bundle")
    return vocabulary


class GNNV2Adapter:
    """Frozen GNN v2 checkpoint -> positive-class probability for one task/view/seed."""

    def __init__(
        self,
        task: str,
        view: str,
        *,
        seed: int = 42,
        graph_mod: str = GRAPH_MOD,
    ) -> None:
        spec = task_spec(task)
        self.task = task
        self.view = view
        self.seed = int(seed)
        if self.view not in VIEWS:
            raise ValueError(f"unknown GNN v2 view {self.view!r}; known: {list(VIEWS)}")
        if graph_mod != GRAPH_MOD:
            raise ValueError(f"online v2 inference only supports graph_mod={GRAPH_MOD!r}")

        self.checkpoint_path = V2_CHECKPOINTS / f"fusion_v2_{task}_{view}_outer_s{self.seed}.pt"
        self.bundle_path = V2_BUNDLES / graph_mod / task / f"{view}.pt"
        if not self.checkpoint_path.exists():
            raise GNNV2Unavailable(f"missing GNN v2 checkpoint: {self.checkpoint_path}")
        if not self.bundle_path.exists():
            raise GNNV2Unavailable(f"missing GNN v2 bundle: {self.bundle_path}")

        self.checkpoint = _torch_load(self.checkpoint_path)
        self.metadata = dict(self.checkpoint.get("metadata") or {})
        self.bundle = _torch_load(self.bundle_path)
        self.vocabulary = _vocabulary_from_bundle(self.bundle)
        self.relation_vocab = _build_relation_vocab(self.bundle)
        self.model_kwargs = dict(self.metadata.get("model_kwargs") or {})
        self.model = V2GraphClassifier(
            bundle=self.bundle,
            config=self._v2_config(),
            **self.model_kwargs,
        )
        self.model.load_state_dict(self.checkpoint["model_state_dict"])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = torch.device("cpu")

    def _v2_config(self) -> dict[str, Any]:
        config = load_v2_config()
        config["graph"] = dict(config.get("graph") or {})
        config["graph"]["bundle_root"] = str(
            GENERATED / "bundles" / "v2" / "outer"
        )
        return config

    @torch.no_grad()
    def probability(self, text: str) -> float:
        build_report = _load_json(Path(STRICT_BUILD_REPORT))
        manifest = build_report["manifests"][self.view]
        from graph_engine.graph_builder import build_graph
        from graph_model.graph_construction.builder import load_graph_config

        graph_cfg = load_graph_config("configs/graph_config.yaml")
        view_config = dict(graph_cfg["views"][self.view])
        view_config["shared_max_nodes"] = int(graph_cfg["shared"]["max_nodes"])
        record = build_graph(
            self.view,
            sample_id=self.task,
            text=str(text),
            graph_build_id=str(manifest["graph_build_id"]),
            config_id=str(manifest["config_id"]),
            view_config=view_config,
            graph_spec_version=str(manifest["graph_spec_version"]),
        )
        data = record_to_v2_data(
            record,
            view=self.view,
            graph_mod=GRAPH_MOD,
            cfg=self._v2_config(),
            vocabulary=self.vocabulary,
            pos_vocab={},
            relation_vocab=self.relation_vocab,
            contextual=None,
            semantic_table=None,
        )
        if data is None:
            raise GNNV2Error(f"{self.task}/{self.view}/s{self.seed}: empty graph for the supplied text")
        batch = Batch.from_data_list([data])
        logit = self.model(batch)
        return float(torch.sigmoid(logit).detach().cpu())

    @torch.no_grad()
    def predict(self, text: str) -> GNNV2Prediction:
        probability = self.probability(str(text))
        return GNNV2Prediction(
            task=self.task, view=self.view, seed=self.seed, probability=probability
        )


def family_probability(
    task: str,
    text: str,
    *,
    adapters: dict[tuple[str, str, int], GNNV2Adapter] | None = None,
) -> float:
    """Mean over views (lexical, syntactic) and seeds (42, 43) of the v2 family."""
    values: list[float] = []
    for view in VIEWS:
        for seed in SEEDS:
            adapter = (adapters or {}).get((task, view, seed))
            if adapter is None:
                adapter = GNNV2Adapter(task, view, seed=seed)
                if adapters is not None:
                    adapters[(task, view, seed)] = adapter
            adapter.task = task
            adapter.view = view
            adapter.seed = seed
            values.append(float(adapter.probability(str(text))))
    return float(sum(values) / len(values))


__all__ = [
    "GRAPH_MOD",
    "SEEDS",
    "VIEWS",
    "GNNV2Adapter",
    "GNNV2Error",
    "GNNV2Prediction",
    "GNNV2Unavailable",
    "family_probability",
]
