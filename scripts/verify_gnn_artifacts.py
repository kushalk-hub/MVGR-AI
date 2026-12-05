#!/usr/bin/env python
"""Read-only safety checks over all generated GNN artifacts.

Verifies that:
  * graph bundles contain no label/target key on any Data object;
  * prediction JSONL files contain only sample_id and probability;
  * checkpoint metadata contains no per-sample labels or truths;
  * the device recorded for every run is CPU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graph_model.graph_construction import persistence  # noqa: E402

FORBIDDEN_NODE_KEYS = {"y", "label", "labels", "target", "y_true", "truth", "gold"}
FORBIDDEN_PRED_KEYS = {"label", "y", "truth", "y_true", "gold"}
ALLOWED_PRED_KEYS = {"sample_id", "probability"}


def main() -> None:
    problems: list[str] = []
    graph_roots = [
        Path("data/derived/gnn/pt"),
        Path("data/derived/gnn/pt_aug"),
        Path("data/derived/gnn/pt_strict"),
        Path("data/derived/gnn/pt_strict_aug"),
    ]
    bundles_checked = 0
    for root in graph_roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.pt")):
            bundle = persistence.load_graph_bundle(path)
            for sample_id, data in bundle["graphs"].items():
                keys = set(data.keys())
                bad = keys & FORBIDDEN_NODE_KEYS
                if bad:
                    problems.append(f"{path} sample {sample_id} has label keys {sorted(bad)}")
            bundles_checked += 1

    pred_checked = 0
    for path in sorted(Path("reports/gnn/generated").rglob("*_validation.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                keys = set(json.loads(line).keys())
                if keys - ALLOWED_PRED_KEYS or keys & FORBIDDEN_PRED_KEYS:
                    problems.append(f"{path}:{line_number} unexpected keys {sorted(keys)}")
        pred_checked += 1

    results_checked = 0
    for path in [
        Path("reports/gnn/generated/results.json"),
        Path("reports/gnn/generated/strict/results.json"),
    ]:
        if not path.exists():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            results_checked += 1
            if row.get("device") != "cpu":
                problems.append(f"{path} {row.get('run_id')} device={row.get('device')!r}")
            for key in ("best_sample_ids", "best_probabilities", "best_truths", "truth"):
                if key in row:
                    problems.append(f"{path} {row.get('run_id')} leaks per-sample arrays via {key}")

    print(f"Bundles checked: {bundles_checked}")
    print(f"Prediction files checked: {pred_checked}")
    print(f"Result rows checked: {results_checked}")
    if problems:
        print(f"FAIL ({len(problems)} problems):")
        for problem in problems[:50]:
            print(f"  - {problem}")
        raise SystemExit(1)
    print("ARTIFACT_VERIFICATION_OK — no labels in graphs, predictions or result rows; all CPU")


if __name__ == "__main__":
    main()
