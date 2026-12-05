"""CLI orchestrator for MVGR-AI GNN v2 experiments.

All stages are validation-only; the locked test partition is never read.
Run from the repository root with PYTHONPATH=mvgr-ai-gnn-v2;.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

from gnn_v2.config import load_config  # noqa: E402

STAGE_ORDER = (
    "prepare", "baseline", "rgcn", "gatv2", "sage", "pooling", "node",
    "graphmod", "optuna", "best_bert", "multiseed", "reports", "verify",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGE_ORDER + ("all",), default="all")
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=8,
                        help="epoch cap for grid experiments (early stopping active)")
    parser.add_argument("--final-epochs", type=int, default=10,
                        help="epoch cap for finalists")
    parser.add_argument("--optuna-trials", type=int, default=8)
    parser.add_argument("--seeds", default="42,43,44")
    args = parser.parse_args()

    config = load_config(args.config)
    stages = STAGE_ORDER if args.stage == "all" else (args.stage,)
    experiments = importlib.import_module("gnn_v2.experiments")
    data = importlib.import_module("gnn_v2.data")
    for stage in stages:
        print(f"\n=== GNN v2 stage: {stage} ===", flush=True)
        if stage == "prepare":
            data.prepare_bundles(config)
        elif stage == "optuna":
            experiments.run_optuna(config, n_trials=args.optuna_trials)
        elif stage == "multiseed":
            seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
            experiments.run_multiseed(config, seeds=seeds, epochs=args.final_epochs)
        elif stage == "reports":
            import generate_reports_v2  # type: ignore[import-not-found]

            generate_reports_v2.main(config)
        elif stage == "verify":
            import verify_v2  # type: ignore[import-not-found]

            verify_v2.main(config)
        else:
            epochs = args.final_epochs if stage == "best_bert" else args.epochs
            function_names = {
                "node": "run_node_representations",
                "graphmod": "run_graph_mods",
            }
            function = getattr(experiments, function_names.get(stage, f"run_{stage}"))
            function(config, epochs=epochs)
    print("\nGNN_V2_STAGE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
