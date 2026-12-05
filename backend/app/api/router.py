"""Top-level API v1 router."""

from fastapi import APIRouter

from app.api.routes.analytics import router as analytics_router
from app.api.routes.bonds import router as bonds_router
from app.api.routes.comparables import router as comparables_router
from app.api.routes.health import router as health_router
from app.api.routes.modules import router as modules_router
from app.api.routes.valuation import router as valuation_router
from app.api.routes.valuations import router as valuations_router

api_router = APIRouter()
api_router.include_router(analytics_router)
api_router.include_router(health_router)
api_router.include_router(modules_router)
api_router.include_router(bonds_router)
api_router.include_router(comparables_router)
api_router.include_router(valuation_router)
api_router.include_router(valuations_router)
