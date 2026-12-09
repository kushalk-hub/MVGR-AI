"""HTTP routes for the MVGR-AI API."""

from backend.routes.analyze import router as analyze_router
from backend.routes.analyses import router as analyses_router
from backend.routes.contracts import router as contracts_router
from backend.routes.health import router as health_router
from backend.routes.predict import router as predict_router

ROUTERS = (health_router, contracts_router, analyze_router, predict_router, analyses_router)

__all__ = [
    "ROUTERS",
    "analyses_router",
    "analyze_router",
    "contracts_router",
    "health_router",
    "predict_router",
]
