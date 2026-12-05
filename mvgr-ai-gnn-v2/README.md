# MVGR-AI GNN v2 (isolated experimental branch)

This directory contains a standalone GNN research branch. It never imports or
modifies the finalized deterministic pipeline or the validated GNN v1 branch.

## Layout

- `configs/gnn_v2_config.yaml` — immutable experiment configuration.
- `configs/gnn_v2_best.yaml` — generated after experiments from validation-only selection.
- `gnn_v2/` — config loader, label-free graph bundles, model zoo, trainer, experiments.
- `scripts/run_v2.py` — stage orchestrator.
- `scripts/smoke_test_v2.py` — structural checks before training.
- `scripts/generate_reports_v2.py` — writes the ten reports in `reports/gnn_v2/`.
- `scripts/verify_v2.py` — leakage, integrity, CPU and reproducibility checks.
- `data/bundles/` — five independent graph mods (`base`, `semantic`, `longdist`,
  `relspecific`, `position`) under separate track/view directories.
- `checkpoints/` — validation-selected model checkpoints.

## Execution (from the repository root)

```powershell
$env:PYTHONPATH = 'mvgr-ai-gnn-v2;.'

# 0. Structural smoke test (no training)
.\.venv\Scripts\python.exe mvgr-ai-gnn-v2\scripts\smoke_test_v2.py

# 1. Full ordered pipeline
.\.venv\Scripts\python.exe mvgr-ai-gnn-v2\scripts\run_v2.py --stage all

# Individual stages, in required order:
# prepare, baseline, rgcn, gatv2, sage, pooling, node,
# graphmod, optuna, best_bert, multiseed, reports, verify
.\.venv\Scripts\python.exe mvgr-ai-gnn-v2\scripts\run_v2.py --stage rgcn --epochs 8
```

Every stage writes its own JSONL result file under
`reports/gnn_v2/generated/metrics/`, so experiments never overwrite one another.

## Leakage policy

- Strict connected-component splitting is reused from validated v1 code.
- Token, POS and relation vocabularies are fitted on training rows only.
- Optuna optimises macro-F1 on inner validation folds carved from the training partition.
- Nested thresholds are selected on training-side group folds.
- The locked test partition is never read by any v2 experiment.
- Graph `Data` objects contain no labels, sample metadata or target identifiers.
  `sample_id` is an alignment key only and is never consumed by a model.

## CPU only

`config.load_config()` rejects any `execution.device` other than `cpu`, and all
trainers explicitly bind `torch.device('cpu')`. CUDA is never requested.
