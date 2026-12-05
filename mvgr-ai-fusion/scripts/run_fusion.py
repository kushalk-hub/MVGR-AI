#!/usr/bin/env python
"""Isolated fusion research runner. Never commits, pushes, or touches test data."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parents[2]
FUSION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FUSION_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from fusion_research import context, deterministic, fusion, gnn, paths, reports, task_studies  # noqa: E402

STAGES = (
    "verify", "prepare", "deterministic", "gnn_v1", "gnn_v2",
    "phase1", "phase2", "fusion", "report", "all",
)
SPLIT_TAGS = ("outer", "fold0", "fold1", "fold2")


def stage_names(requested: str) -> list[str]:
    if requested == "all":
        return ["prepare", "deterministic", "gnn_v1", "gnn_v2", "phase1", "phase2", "fusion", "report"]
    return [requested]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()

    paths.ensure_dirs()
    if not (paths.GENERATED / "artifact_snapshot_before.json").exists():
        paths.write_snapshot("artifact_snapshot_before.json", paths.protected_snapshot())

    started = time.perf_counter()
    ctx = context.load_context()
    print(f"[fusion] dataset sha256={ctx.dataset_sha256}; strict splits verified", flush=True)

    for stage in stage_names(args.stage):
        stage_started = time.perf_counter()
        print(f"[fusion] stage={stage}", flush=True)
        if stage == "prepare":
            print(f"[fusion] prepared {len(ctx.outer)} tracks x 3 inner folds", flush=True)
        elif stage == "deterministic":
            deterministic.generate(ctx, list(SPLIT_TAGS))
            deterministic.shipped_predictions(ctx)
        elif stage == "gnn_v1":
            gnn.generate_v1(ctx, list(SPLIT_TAGS), args.seeds)
        elif stage == "gnn_v2":
            gnn.generate_v2(ctx, list(SPLIT_TAGS), args.seeds)
        elif stage == "phase1":
            reports.phase1(ctx, args.seeds)
        elif stage == "phase2":
            task_studies.consistency(ctx, args.seeds)
            task_studies.task5(ctx, args.seeds)
            task_studies.biscope(ctx, args.seeds)
        elif stage == "fusion":
            selection = fusion.find_best_candidate(ctx, args.seeds)
            fusion.evaluate_final(ctx, args.seeds, selection)
            fusion.seed_consistency(ctx, args.seeds, selection)
        elif stage == "report":
            reports.write_reports(ctx, args.seeds)
            outcome = reports.verify(ctx)
            print(f"[fusion] verification_passed={outcome['verification_passed']}", flush=True)
        elif stage == "verify":
            outcome = reports.verify(ctx)
            print(f"[fusion] verification_passed={outcome['verification_passed']}", flush=True)
        print(f"[fusion] stage={stage} completed in {time.perf_counter() - stage_started:.1f}s", flush=True)
    print(f"[fusion] total {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
