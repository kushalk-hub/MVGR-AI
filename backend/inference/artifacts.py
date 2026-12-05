"""Frozen artifact paths, SHA-256 manifests and deployment directories.

Phase 1 of the integration records the exact bytes of every protected input
before anything is written. The manifest is a read-only audit trail: it is
written to ``reports/frontend_integration/artifact_manifest.json`` and the
original artifacts are never modified.

New deterministic deployment bundles live under ``models/deployment/`` so the
incompatible shipped ``models/deterministic/best_model.pkl`` is never touched.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from shared.paths import REPO_ROOT

# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
REPORTS = REPO_ROOT / "reports"
FUSION_REPORTS = REPORTS / "fusion"
GENERATED = FUSION_REPORTS / "generated"

SPLITS = GENERATED / "splits"
PREDICTIONS = GENERATED / "predictions"
METRICS = GENERATED / "metrics"
BUNDLES = GENERATED / "bundles"

V1_OUTER = GENERATED / "v1" / "outer"
V1_CHECKPOINTS = V1_OUTER / "checkpoints"
V1_VOCABULARIES = V1_OUTER / "vocabularies"
V1_BUNDLES = BUNDLES / "v1" / "outer" / "pt_aug"
V1_EMBEDDINGS = V1_OUTER / "embeddings"

V2_OUTER = GENERATED / "v2" / "outer"
V2_CHECKPOINTS = V2_OUTER / "checkpoints"
V2_BUNDLES = BUNDLES / "v2" / "outer"
V2_STATIC = V2_BUNDLES / "bert_static"

DATASET = REPO_ROOT / "10000.csv"
FEATURE_MATRIX = REPO_ROOT / "data" / "processed" / "fingerprinting_10k" / "fused_multiview_features.csv"
GRAPH_BUILD_REPORT = REPORTS / "gnn" / "generated" / "strict" / "manifests" / "graph_build_report.json"
GRAPH_CONFIG = REPO_ROOT / "configs" / "graph_config.yaml"
V1_CONFIG = REPO_ROOT / "configs" / "gnn_config.yaml"
V2_CONFIG = REPO_ROOT / "mvgr-ai-gnn-v2" / "configs" / "gnn_v2_config.yaml"
FUSION_SPLITS = SPLITS / "fusion_splits.json"
XGBOOST_BEST_PARAMS = REPO_ROOT / "outputs" / "deterministic" / "tuning" / "xgboost_best_params.json"

#: Production deterministic bundles. Never an existing model directory.
DEPLOYMENT = REPO_ROOT / "models" / "deployment"
DETERMINISTIC_DEPLOYMENT = DEPLOYMENT / "deterministic"

#: Incompatible shipped bundle: hashed but never loaded for the strict fusion.
SHIPPED_DETERMINISTIC = REPO_ROOT / "models" / "deterministic" / "best_model.pkl"
SHIPPED_DETERMINISTIC_METADATA = REPO_ROOT / "models" / "deterministic" / "model_metadata.json"

GLTR_DIR = REPO_ROOT / "models" / "gltr" / "gpt2"

DATASET_SHA256 = "736a7ea9da1835199a640f68788596185e00931f9496b9d3c7b39eac94257ad9"

TASKS = ("task1", "task2", "task5", "biscope_ai_only")
SEEDS = (42, 43)
VIEWS = ("lexical", "syntactic")

MANIFEST_PATH = REPORTS / "frontend_integration" / "artifact_manifest.json"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset() -> str:
    actual = sha256_file(DATASET)
    if actual != DATASET_SHA256:
        raise RuntimeError(
            f"dataset SHA-256 mismatch: expected {DATASET_SHA256}, got {actual}"
        )
    return actual


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _files(directory: Path, pattern: str) -> list[Path]:
    return sorted(path for path in directory.glob(pattern) if path.is_file())


def _record(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            continue
        records.append(
            {
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return records


def _group(name: str, paths: Iterable[Path]) -> tuple[str, list[dict[str, Any]]]:
    return name, _record(paths)


def protected_groups() -> dict[str, list[dict[str, Any]]]:
    """Every artifact the real-inference work must not modify."""
    groups = dict(
        [
            _group(
                "dataset_and_features",
                [DATASET, FEATURE_MATRIX],
            ),
            _group(
                "configs",
                [
                    V1_CONFIG,
                    GRAPH_CONFIG,
                    V2_CONFIG,
                    XGBOOST_BEST_PARAMS,
                ],
            ),
            _group(
                "split_and_graph_manifests",
                [
                    FUSION_SPLITS,
                    GRAPH_BUILD_REPORT,
                    REPORTS / "gnn" / "generated" / "strict" / "manifests" / "all_splits.json",
                    REPORTS / "gnn" / "generated" / "strict" / "results.json",
                    REPORTS / "gnn" / "generated" / "strict" / "ensemble_results.json",
                    REPORTS / "gnn_v2" / "generated" / "metrics" / "all_results.jsonl",
                    REPORTS / "gnn_v2" / "generated" / "metrics" / "optuna_best.json",
                ],
            ),
            _group("fusion_metrics", _files(METRICS, "*.json")),
            _group("fusion_predictions", _files(PREDICTIONS, "*.jsonl")),
            _group("gnn_v1_checkpoints", _files(V1_CHECKPOINTS, "*.pt")),
            _group("gnn_v1_vocabularies", _files(V1_VOCABULARIES, "*.json")),
            _group("gnn_v1_bundles", _files(V1_BUNDLES, "**/*.pt")),
            _group(
                "gnn_v1_embeddings",
                _files(V1_EMBEDDINGS, "*.npy"),
            ),
            _group("gnn_v2_checkpoints", _files(V2_CHECKPOINTS, "*.pt")),
            _group("gnn_v2_bundles", _files(V2_BUNDLES / "base", "**/*.pt")),
            _group("gnn_v2_embeddings", _files(V2_STATIC, "*.npy")),
            _group(
                "shipped_deterministic_incompatible",
                [SHIPPED_DETERMINISTIC, SHIPPED_DETERMINISTIC_METADATA],
            ),
            _group("gltr_gpt2_resources", _files(GLTR_DIR, "*")),
            _group(
                "source_modules",
                [
                    REPO_ROOT / "detection" / "train_models.py",
                    REPO_ROOT / "detection" / "preprocessing.py",
                    REPO_ROOT / "detection" / "predictor.py",
                    REPO_ROOT / "detection" / "text_features.py",
                    REPO_ROOT / "detection" / "feature_alignment.py",
                    REPO_ROOT / "graph_model" / "tracks.py",
                    REPO_ROOT / "graph_model" / "datasets" / "graph_dataset.py",
                    REPO_ROOT / "graph_model" / "datasets" / "vocabulary.py",
                    REPO_ROOT / "graph_model" / "models" / "base.py",
                    REPO_ROOT / "graph_model" / "models" / "embeddings.py",
                    REPO_ROOT / "graph_engine" / "graph_builder" / "lexical_graph.py",
                    REPO_ROOT / "graph_engine" / "graph_builder" / "syntactic_graph.py",
                    REPO_ROOT / "mvgr-ai-gnn-v2" / "gnn_v2" / "data.py",
                    REPO_ROOT / "mvgr-ai-gnn-v2" / "gnn_v2" / "models.py",
                    REPO_ROOT / "mvgr-ai-fusion" / "fusion_research" / "fusion.py",
                    REPO_ROOT / "mvgr-ai-fusion" / "fusion_research" / "deterministic.py",
                ],
            ),
        ]
    )
    return groups


def split_hash(task: str) -> str:
    """SHA-256 of one task's strict split record (ids only, order-independent)."""
    manifest = json.loads(FUSION_SPLITS.read_text(encoding="utf-8"))
    record = manifest["tracks"][task]
    payload = {
        "task": task,
        "outer_train_ids": sorted(record["outer_train_ids"]),
        "outer_validation_ids": sorted(record["outer_validation_ids"]),
        "outer_test_ids": sorted(record.get("outer_test_ids", [])),
    }
    return sha256_json(payload)


def build_manifest() -> dict[str, Any]:
    dataset_sha = verify_dataset()
    groups = protected_groups()
    flat = [item for items in groups.values() for item in items]
    combined = hashlib.sha256(
        "\n".join(f"{item['path']}:{item['sha256']}" for item in flat).encode("utf-8")
    ).hexdigest()
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repository_head": _git_head(),
        "dataset_sha256": dataset_sha,
        "dataset_sha256_matches_manifest": dataset_sha == DATASET_SHA256,
        "combined_sha256": combined,
        "file_count": len(flat),
        "groups": groups,
    }


def _git_head() -> str | None:
    try:
        head = (REPO_ROOT / ".git" / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if head.startswith("ref: "):
        ref = head.split(" ", 1)[1].strip()
        try:
            return (REPO_ROOT / ".git" / ref).read_text(encoding="utf-8").strip()
        except OSError:
            return None
    return head or None


def write_manifest(path: str | Path | None = None) -> Path:
    target = Path(path) if path else MANIFEST_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    target.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


def ensure_deployment_dirs() -> None:
    for task in TASKS:
        (DETERMINISTIC_DEPLOYMENT / task).mkdir(parents=True, exist_ok=True)


__all__ = [
    "BUNDLES",
    "DATASET",
    "DATASET_SHA256",
    "DEPLOYMENT",
    "DETERMINISTIC_DEPLOYMENT",
    "FEATURE_MATRIX",
    "FUSION_SPLITS",
    "GENERATED",
    "GRAPH_BUILD_REPORT",
    "GRAPH_CONFIG",
    "MANIFEST_PATH",
    "METRICS",
    "PREDICTIONS",
    "REPORTS",
    "SEEDS",
    "SHIPPED_DETERMINISTIC",
    "SPLITS",
    "TASKS",
    "V1_BUNDLES",
    "V1_CHECKPOINTS",
    "V1_CONFIG",
    "V1_EMBEDDINGS",
    "V1_OUTER",
    "V1_VOCABULARIES",
    "V2_BUNDLES",
    "V2_CHECKPOINTS",
    "V2_CONFIG",
    "V2_OUTER",
    "V2_STATIC",
    "VIEWS",
    "build_manifest",
    "ensure_deployment_dirs",
    "sha256_file",
    "sha256_json",
    "split_hash",
    "verify_dataset",
    "write_manifest",
]
