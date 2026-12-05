# MVGR-AI fusion research branch (isolated)

This directory is a **new, isolated** post-GNN-v2 research branch. It never writes
inside the deterministic pipeline, GNN v1, GNN v2, their configs, checkpoints or
reports. All generated artifacts live under `reports/fusion/`.

- Dataset: read-only `10000.csv`, SHA-256 verified on every run.
- Splits: strict connected components (`link_source_rows=True`,
  `link_near_duplicates=True`); test partition is always empty.
- Labels: read only from `Cohort.labels`; prediction files contain exactly
  `{"sample_id", "probability"}` and no truth values.
- OOF: models are refit on each inner fold of the strict outer train. Fusion
  weights and thresholds are fitted on those OOF probabilities only; the outer
  validation split is used solely for final evaluation.
- No commits and no pushes are performed by any script here.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe mvgr-ai-fusion/scripts/run_fusion.py --stage all --seeds 42
```

Stages: `verify`, `prepare`, `deterministic`, `gnn_v1`, `gnn_v2`, `phase1`,
`phase2`, `fusion`, `report`, `all`.

To add a second seed, generate its model predictions first, then rerun the
analysis stages with both seeds:

```powershell
.\.venv\Scripts\python.exe mvgr-ai-fusion/scripts/run_fusion.py --stage gnn_v1 --seeds 43
.\.venv\Scripts\python.exe mvgr-ai-fusion/scripts/run_fusion.py --stage gnn_v2 --seeds 43
.\.venv\Scripts\python.exe mvgr-ai-fusion/scripts/run_fusion.py --stage phase1 --seeds 42 43
.\.venv\Scripts\python.exe mvgr-ai-fusion/scripts/run_fusion.py --stage phase2 --seeds 42 43
.\.venv\Scripts\python.exe mvgr-ai-fusion/scripts/run_fusion.py --stage fusion --seeds 42 43
.\.venv\Scripts\python.exe mvgr-ai-fusion/scripts/run_fusion.py --stage report --seeds 42 43
```

The `fusion` stage writes `generated/metrics/fusion_seed_consistency.json`, which
refits the OOF-selected rule independently per seed and records per-fold OOF
macro-F1 alongside validation metrics. Deterministic refits are seed-independent,
so their canonical seed-42 prediction files are reused.
