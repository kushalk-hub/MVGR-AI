"""FastAPI application for the online MVGR-AI pipeline.

Endpoints
---------
GET  /health                     liveness plus model-bundle availability
GET  /v1/contracts/versions      every contract version served by this build
POST /v1/analyze                 contract-valid analysis report
GET  /api/health                 inference gate and prediction-artifact status
GET  /api/models                 task/class mappings and finalized fusion config
POST /api/predict                task-aware prediction or honest "unavailable"
POST /api/predict/batch          ordered batch prediction with per-item errors
POST /api/analyses               run one prediction and persist it
GET  /api/analyses               persisted analysis history (full records)
GET  /api/analyses/{id}          one persisted analysis
GET  /api/analyses/{id}/graph    stored lexical/syntactic graphs
GET  /api/analyses/{id}/evidence stored fingerprint/watermark evidence
DELETE /api/analyses/{id}        authorized deletion (MVGR_ADMIN_TOKEN)

The API is deliberately honest: without an approved model bundle it returns a
valid report with ``classification.status = "unavailable"`` instead of a guess.
The ``/api`` prediction endpoints follow the same rule and never fabricate
probabilities or timing.
"""

from __future__ import annotations

import os
from pathlib import Path

# Load the local (git-ignored) ``.env`` so MVGR_ENABLE_INFERENCE and the other
# documented settings actually take effect when the API is started directly
# (``uvicorn backend.main:app`` or ``python mvgr.py serve``). Real environment
# variables always win (override=False). Missing python-dotenv is non-fatal:
# the documented launch commands set the variables explicitly.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
except Exception:
    pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes import ROUTERS

app = FastAPI(
    title="MVGR-AI analysis API",
    version="0.1.0",
    description=(
        "Evidence-reporting API for AI-text analysis. Reports never claim that a "
        "missing watermark or a missing model proves human authorship."
    ),
)

_origins = [
    origin.strip()
    for origin in os.environ.get("MVGR_API_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if _origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Admin-Token"],
    )

for router in ROUTERS:
    app.include_router(router)
