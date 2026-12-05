"""Verification suite for the isolated GNN v2 branch."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

from gnn_v2.config import load_config  # noqa: E402
from gnn_v2.data import GRAPH_MODS, bundle_path, read_view_records_v2  # noqa: E402
from gnn_v2.experiments import STAGES, experiment_context, read_stage  # noqa: E402
from gnn_v2.trainer import train_model_v2  # noqa: E402
from graph_model.datasets.vocabulary import TokenVocabulary  # noqa: E402
from graph_model.evaluation.threshold import read_prediction_file  # noqa: E402

ALLOWED_DATA_KEYS = {
    "x", "token_ids", "pos_ids", "bucket_ids", "edge_index", "edge_attr",
    "edge_rel", "edge_type", "edge_index_bi", "edge_type_bi", "context",
    "sample_id", "num_nodes",
}
ALLOWED_MODEL_ATTRS = {
    "x", "token_ids", "pos_ids", "bucket_ids", "edge_index", "edge_attr",
    "edge_rel", "edge_type", "edge_index_bi", "edge_type_bi", "context",
    "batch",
}


def _check(condition: bool, name: str, findings: dict[str, Any], detail: str = "") -> None:
    findings[name] = {"passed": bool(condition), "detail": detail}
    print(f"[verify] {'PASS' if condition else 'FAIL'} {name}"
          + (f" -- {detail}" if detail else ""), flush=True)


def main(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    findings: dict[str, Any] = {}

    # 1. dataset hash
    dataset_path = ROOT / config["dataset"]["path"]
    actual_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    _check(actual_sha == config["dataset"]["sha256"], "dataset_sha256_unchanged",
           findings, actual_sha)

    # 2. deterministic/test files untouched (tracked files only)
    tracked = subprocess.run(
        ["git", "diff", "--name-only", "--",
         "deterministic/", "detection/", "gltr/", "watermark/", "fingerprinting/",
         "configs/graph_config.yaml", "10000.csv", "frontend/index.html"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    changed = [line for line in tracked.stdout.splitlines() if line.strip()]
    _check(not changed, "deterministic_and_test_files_unchanged", findings, str(changed))

    # 3. bundles
    bundle_errors: list[str] = []
    vocab_hashes: dict[tuple[str, str], set[str]] = {}
    densities: dict[str, float] = {}
    n_bundles = 0
    for track in ("task1", "task2", "task5", "biscope_ai_only"):
        for view in config["graph"]["views"]:
            hashes: set[str] = set()
            for mod in GRAPH_MODS:
                path = bundle_path(config, track, view, mod)
                if not path.exists():
                    bundle_errors.append(f"missing {path}")
                    continue
                payload = __import__("torch").load(
                    str(path), map_location="cpu", weights_only=False
                )
                n_bundles += 1
                if payload.get("dataset_sha256") != actual_sha:
                    bundle_errors.append(f"sha mismatch {path}")
                train_ids = set(payload["train_ids"])
                validation_ids = set(payload["validation_ids"])
                if train_ids & validation_ids:
                    bundle_errors.append(f"split overlap {path}")
                if payload.get("test_ids"):
                    bundle_errors.append(f"test ids populated {path}")
                hashes.add(str(payload["vocabulary_sha256"]))
                edge_counts = [graph.edge_index.size(1) for graph in payload["graphs"].values()]
                node_counts = [graph.num_nodes for graph in payload["graphs"].values()]
                densities[mod] = sum(edge_counts) / max(sum(node_counts) ** 2, 1)
                for sample_id, graph in payload["graphs"].items():
                    extra = set(graph.keys()) - ALLOWED_DATA_KEYS
                    if extra:
                        bundle_errors.append(f"forbidden keys {extra} in {path}:{sample_id}")
                    if graph.x.shape[1] != len(payload["numeric_features"]):
                        bundle_errors.append(f"numeric feature mismatch {path}:{sample_id}")
                    if "y" in graph or "label" in graph:
                        bundle_errors.append(f"label in graph {path}:{sample_id}")
            vocab_hashes[(track, view)] = hashes
    _check(n_bundles == 40, "all_40_bundles_present", findings, f"count={n_bundles}")
    _check(not bundle_errors, "bundle_label_and_split_integrity", findings,
           str(bundle_errors[:5]))
    _check(all(len(hashes) == 1 for hashes in vocab_hashes.values()),
           "vocabulary_consistent_across_graph_mods", findings,
           str({f"{k[0]}|{k[1]}": len(v) for k, v in vocab_hashes.items()}))
    _check(all(value < 0.05 for value in densities.values()),
           "graph_density_not_excessive", findings,
           str({key: round(value, 6) for key, value in densities.items()}))

    # 4. train-only vocabulary fitting (one representative bundle)
    build_report = json.loads(
        (ROOT / config["graph"]["v1_build_report"]).read_text(encoding="utf-8")
    )
    records = read_view_records_v2(config, build_report, "lexical")
    config, cohorts, splits = experiment_context(config)
    train_ids = set(splits["task1"]["train_ids"])
    bundle = __import__("torch").load(
        str(bundle_path(config, "task1", "lexical", "base")),
        map_location="cpu", weights_only=False,
    )
    recomputed = TokenVocabulary.fit(
        [record for record in records if str(record["sample_id"]) in train_ids],
        min_count=int(config["model"]["vocabulary"]["min_count"]),
        max_size=int(config["model"]["vocabulary"]["max_size"]),
    )
    _check(recomputed.sha256 == bundle["vocabulary_sha256"],
           "vocabulary_fitted_on_training_rows_only", findings,
           f"train_only={recomputed.sha256[:12]} bundle={bundle['vocabulary_sha256'][:12]}")

    # 5. model inputs contain no forbidden identifiers (static source check)
    model_source = (Path(__file__).resolve().parents[1] / "gnn_v2" / "models.py").read_text(
        encoding="utf-8"
    )
    import re

    used_attrs = set(re.findall(r"\bdata\.([A-Za-z_]\w*)", model_source))
    forbidden_hits = sorted(used_attrs - ALLOWED_MODEL_ATTRS)
    _check(not forbidden_hits, "no_forbidden_features_in_model_source", findings,
           str(forbidden_hits))
    _check("sample_id" not in model_source, "sample_ids_never_consumed_by_model",
           findings)

    # 6. CPU-only and complete experiment tracking
    records = [r for stage in STAGES for r in read_stage(config, stage)]
    device_ok = all(str(r.get("device", "cpu")).lower() == "cpu" for r in records)
    _check(device_ok, "cpu_only_experiments", findings, f"runs={len(records)}")
    required = (
        "run_id", "experiment", "architecture", "view", "graph_mod", "pooling",
        "node_features", "hidden_dim", "layers", "attention_heads", "dropout",
        "learning_rate", "weight_decay", "seed", "metrics", "training_seconds",
        "inference_seconds",
    )
    failures = [r for r in records if "error" in r]
    complete = [r for r in records if "error" not in r]
    missing = [
        (r["run_id"], [key for key in required if key not in r])
        for r in complete if any(key not in r for key in required)
    ]
    _check(not missing, "experiment_tracking_complete", findings, str(missing[:3]))
    _check(bool(records), "experiments_recorded", findings, f"runs={len(records)}")

    # 7. reproducibility (two identical short runs, same seed)
    repro_dir = Path(config["output"]["predictions"])
    try:
        for suffix in ("A", "B"):
            train_model_v2(
                config=config, bundle=bundle, cohort=cohorts["task1"],
                split=splits["task1"], run_id=f"VERIFY_REPRO_{suffix}", seed=7,
                model_kwargs={
                    "architecture": "gcn", "embedding_source": "learned",
                    "pooling": "mean", "hidden_dim": 16, "layers": 2,
                },
                train_kwargs={"epochs": 2}, epochs=2,
            )
        ids_a, probs_a = read_prediction_file(repro_dir / "VERIFY_REPRO_A_validation.jsonl")
        ids_b, probs_b = read_prediction_file(repro_dir / "VERIFY_REPRO_B_validation.jsonl")
        identical = ids_a == ids_b and all(abs(a - b) < 1e-12 for a, b in zip(probs_a, probs_b))
        _check(identical, "deterministic_reproducibility", findings,
               f"rows={len(probs_a)}")
    except Exception as error:
        _check(False, "deterministic_reproducibility", findings,
               f"{type(error).__name__}: {error}")

    passed = sum(1 for item in findings.values() if item["passed"])
    total = len(findings)
    summary = {"passed": passed, "total": total, "findings": findings}
    summary_path = Path(config["output"]["metrics"]) / "verification.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[verify] {passed}/{total} checks passed", flush=True)
    return summary


if __name__ == "__main__":
    main()
