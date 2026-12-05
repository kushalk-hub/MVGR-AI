"""Real online inference adapters for the finalized MVGR-AI pipeline.

The modules in this package are the production counterparts of the verified
scratch adapters described in
``reports/frontend_integration/real_inference_readiness.md``:

``artifacts``     protected-artifact paths, SHA-256 manifest and deployment dirs
``deterministic`` raw text -> strict-split XGBoost positive-class probability
``gnn_v1``        raw text -> GNN v1 checkpoint probability (both views/seeds)
``gnn_v2``        raw text -> GNN v2 checkpoint probability (both views/seeds)
``fusion``        finalized per-task fusion arithmetic (verbatim)
``pipeline``      startup loader and the single end-to-end predictor

Nothing here fits, tunes, calibrates or rewrites a finalized artifact. The
deterministic deployment bundles were produced once by the authorized strict
refit in ``scripts/refit_deterministic_strict.py``.
"""

from __future__ import annotations

__all__: list[str] = []
