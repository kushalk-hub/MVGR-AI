# MVGR-AI GNN branch

Independent, CPU-only graph neural network pipelines for `10000.csv`.
This package does **not** touch the completed deterministic branch or the
teammate's `graph_engine/` implementation, and it does **not** implement a
deterministic+GNN hybrid (that is a separate future stage).

## Layout

```
graph_model/
  tracks.py                 track/target definitions, family-disjoint splits
  graph_construction/       build + validate + persist graph exports (.pt)
  datasets/                 train-only vocabulary, label-free Data conversion, loaders
  models/                   GCN / GraphSAGE / GAT + MLP head
  training/                 CPU trainer, early stopping, checkpointing
  evaluation/               metrics, curves, confusion matrices, reports
configs/gnn_config.yaml     single source of truth
scripts/train_gnn.py        end-to-end orchestrator
```

## Key correctness properties

- **Direction preserved:** syntactic dependency edges stay head→child. The
  legacy `graph_engine/gnn/dataset.py::record_to_data` symmetrizes edges and is
  deliberately not used.
- **No label leakage:** labels live in split manifests and are joined only by a
  loader collate function; they are never node/edge features, never in a `.pt`
  graph bundle, and never in a prediction file (IDs + probabilities only).
- **Train-only preprocessing:** vocabulary and class weights come from training
  rows only; checkpoints and thresholds are selected on validation only.
- **CPU only:** device is explicitly `torch.device("cpu")`.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts/train_gnn.py --stage audit
.\.venv\Scripts\python.exe scripts/train_gnn.py --stage build
.\.venv\Scripts\python.exe scripts/train_gnn.py --stage pilot
.\.venv\Scripts\python.exe scripts/train_gnn.py --stage train
.\.venv\Scripts\python.exe scripts/train_gnn.py --stage evaluate
.\.venv\Scripts\python.exe scripts/train_gnn.py --stage report
```

All generated files are written under Git-ignored directories:
`data/derived/gnn/`, `reports/gnn/generated/`.
