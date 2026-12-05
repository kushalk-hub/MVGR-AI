"""Read-only repository paths plus the fusion-only output tree."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
FUSION_ROOT = REPO_ROOT / "mvgr-ai-fusion"
REPORT_ROOT = REPO_ROOT / "reports" / "fusion"
GENERATED = REPORT_ROOT / "generated"

SPLITS = GENERATED / "splits"
PREDICTIONS = GENERATED / "predictions"
METRICS = GENERATED / "metrics"
BUNDLES = GENERATED / "bundles"
MANIFESTS = GENERATED / "manifests"

DATASET = REPO_ROOT / "10000.csv"
FEATURE_MATRIX = REPO_ROOT / "data" / "processed" / "fingerprinting_10k" / "fused_multiview_features.csv"
V1_CONFIG = REPO_ROOT / "configs" / "gnn_config.yaml"
V2_CONFIG = REPO_ROOT / "mvgr-ai-gnn-v2" / "configs" / "gnn_v2_config.yaml"
V1_STRICT_BUILD_REPORT = REPO_ROOT / "reports" / "gnn" / "generated" / "strict" / "manifests" / "graph_build_report.json"
V1_STRICT_RESULTS = REPO_ROOT / "reports" / "gnn" / "generated" / "strict" / "results.json"
V1_STRICT_ENSEMBLE = REPO_ROOT / "reports" / "gnn" / "generated" / "strict" / "ensemble_results.json"
V1_STRICT_PREDICTIONS = REPO_ROOT / "reports" / "gnn" / "generated" / "strict" / "predictions"
V2_ROOT = REPO_ROOT / "mvgr-ai-gnn-v2"
V2_RESULTS = REPORT_ROOT.parent / "gnn_v2" / "generated" / "metrics" / "all_results.jsonl"
V2_OPTUNA = REPORT_ROOT.parent / "gnn_v2" / "generated" / "metrics" / "optuna_best.json"
V2_PREDICTIONS = REPORT_ROOT.parent / "gnn_v2" / "generated" / "predictions"
V2_CONTEXT_CACHE = V2_ROOT / "data" / "bundles" / "bert_context_global.pt"
DETERMINISTIC_PARAMS = REPO_ROOT / "outputs" / "deterministic" / "tuning" / "xgboost_best_params.json"

DATASET_SHA256 = "736a7ea9da1835199a640f68788596185e00931f9496b9d3c7b39eac94257ad9"


def ensure_dirs() -> None:
    for path in (REPORT_ROOT, GENERATED, SPLITS, PREDICTIONS, METRICS, BUNDLES, MANIFESTS):
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset() -> str:
    actual = sha256_file(DATASET)
    if actual != DATASET_SHA256:
        raise RuntimeError(f"dataset SHA-256 mismatch: expected {DATASET_SHA256}, got {actual}")
    return actual


def _protected_files() -> list[Path]:
    paths = [
        DATASET, V1_CONFIG, V2_CONFIG, V1_STRICT_BUILD_REPORT,
        V1_STRICT_RESULTS, V1_STRICT_ENSEMBLE, V2_RESULTS, V2_OPTUNA,
        DETERMINISTIC_PARAMS,
        REPO_ROOT / "models" / "deterministic" / "best_model.pkl",
        REPO_ROOT / "models" / "deterministic" / "model_metadata.json",
        REPO_ROOT / "scripts" / "train_gnn.py",
        REPO_ROOT / "graph_model" / "tracks.py",
        V2_CONTEXT_CACHE,
    ]
    return [path for path in paths if path.exists()]


def protected_snapshot() -> dict[str, Any]:
    """Hash the specific frozen inputs this branch relies on."""
    return {
        str(path.relative_to(REPO_ROOT)): {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in _protected_files()
    }


def write_snapshot(name: str, payload: dict[str, Any]) -> Path:
    ensure_dirs()
    path = GENERATED / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def read_snapshot(name: str) -> dict[str, Any]:
    path = GENERATED / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
