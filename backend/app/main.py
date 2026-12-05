"""FastAPI application entrypoint and factory for BondIQ."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.core.middleware import RequestContextMiddleware

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize logging on startup and flush clean shutdown telemetry."""
    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    logger.info(
        "BondIQ backend starting",
        extra={"version": settings.app_version, "environment": settings.app_env},
    )
    yield
    logger.info("BondIQ backend shutting down")


def create_app() -> FastAPI:
    """Construct and configure the BondIQ FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="BondIQ — Intelligent Illiquid Asset Valuation & Uncertainty Engine",
        version=settings.app_version,
        description=(
            "Modular fixed-income valuation engine combining deterministic QuantLib pricing, "
            "comparable bond analytics, ML spread prediction, conformal uncertainty calibration, "
            "and OOD monitoring."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestContextMiddleware)

    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_v1_prefix)

    @app.get("/", tags=["root"])
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "health": f"{settings.api_v1_prefix}/health",
            "docs": "/docs",
        }

    return app


app = create_app()
