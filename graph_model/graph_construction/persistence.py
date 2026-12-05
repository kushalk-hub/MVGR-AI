"""Local file-based persistence for PyG graph datasets (.pt).

No SQLite is introduced: JSONL exports are the human-readable contract layer,
and ``.pt`` files are a cache of ``Data`` objects for fast repeated CPU runs.
Labels remain in separate split/vocab manifests and are never stored in a
``Data`` object or a node/edge feature.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def artifact_path(
    config: dict[str, Any], track: str, view: str, feature_mode: str = "base"
) -> Path:
    root = Path(config["graph"]["pt_root"])
    if feature_mode == "aug":
        root = root.parent / f"{root.name}_aug"
    return root / track / f"{view}.pt"


def save_graph_bundle(
    path: str | Path,
    *,
    graphs: dict[str, Any],
    view: str,
    vocabulary_size: int,
    vocabulary_sha256: str,
    build_id: str,
    numeric_features: list[str],
    feature_mode: str = "base",
    pos_vocab_size: int = 1,
    rel_vocab_size: int = 1,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": "1.1.0",
        "view": view,
        "graph_build_id": build_id,
        "vocabulary_size": int(vocabulary_size),
        "vocabulary_sha256": vocabulary_sha256,
        "numeric_features": list(numeric_features),
        "feature_mode": feature_mode,
        "pos_vocab_size": int(pos_vocab_size),
        "rel_vocab_size": int(rel_vocab_size),
        "graphs": graphs,  # dict[sample_id -> torch_geometric.data.Data]
    }
    torch.save(payload, str(path))
    return path


def load_graph_bundle(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"graph bundle not found: {path}")
    return torch.load(str(path), map_location="cpu", weights_only=False)


def bundle_info(path: str | Path) -> dict[str, Any]:
    bundle = load_graph_bundle(path)
    return {
        "path": str(path),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "view": bundle["view"],
        "graph_build_id": bundle["graph_build_id"],
        "vocabulary_size": bundle["vocabulary_size"],
        "vocabulary_sha256": bundle["vocabulary_sha256"],
        "numeric_features": bundle["numeric_features"],
        "feature_mode": bundle.get("feature_mode", "base"),
        "pos_vocab_size": bundle.get("pos_vocab_size", 1),
        "rel_vocab_size": bundle.get("rel_vocab_size", 1),
        "n_graphs": len(bundle["graphs"]),
    }


def write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
