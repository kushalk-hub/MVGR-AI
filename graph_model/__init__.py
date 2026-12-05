"""MVGR-AI GNN branch — independent, CPU-only graph neural network pipelines.

This package is intentionally separate from ``graph_engine/`` (the teammate's
graph code) and from the completed deterministic branch. Nothing here imports
or modifies either of those pipelines, and no deterministic+GNN hybrid is
implemented here.

See ``reports/gnn/00_repository_audit.md`` and ``graph_model/README.md``.
"""

__all__ = ["tracks"]
