"""Explicit domain exception hierarchy and FastAPI handlers."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.core.logging import get_logger
from app.schemas.common import ErrorResponse

logger = get_logger(__name__)


class BondIQError(Exception):
    """Base exception for all BondIQ domain and infrastructure errors."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str = "BONDIQ_INTERNAL_ERROR"

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidInstrumentError(BondIQError):
    """Raised when fixed-income instrument terms are structurally invalid."""

    status_code = 422
    error_code = "INVALID_INSTRUMENT"


class MissingMarketDataError(BondIQError):
    """Raised when required curve, benchmark, or reference market data is absent."""

    status_code = 422
    error_code = "MISSING_MARKET_DATA"


class CurveExtrapolationError(BondIQError):
    """Raised when a tenor lies outside the supported curve domain under RAISE policy."""

    status_code = 422
    error_code = "CURVE_EXTRAPOLATION_DENIED"


class ValuationComputationError(BondIQError):
    """Raised when deterministic pricing or cash flow scheduling fails."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code = "VALUATION_COMPUTATION_ERROR"


class ModelNotTrainedError(BondIQError):
    """Raised when inference is requested before a calibrated model artifact is loaded."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "MODEL_NOT_TRAINED"


class ModuleNotImplementedError(BondIQError):
    """Raised when an unimplemented foundation module endpoint or service is invoked."""

    status_code = status.HTTP_501_NOT_IMPLEMENTED
    error_code = "MODULE_NOT_IMPLEMENTED"


class DatabaseUnavailableError(BondIQError):
    """Raised when persistence or audit logging cannot reach PostgreSQL."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "DATABASE_UNAVAILABLE"


class DuplicateRequestIdError(BondIQError):
    """Raised when a client reuses X-Request-ID with a different valuation payload."""

    status_code = status.HTTP_409_CONFLICT
    error_code = "DUPLICATE_REQUEST_ID"


def register_exception_handlers(app: FastAPI) -> None:
    """Attach structured JSON exception handlers to the FastAPI application."""

    @app.exception_handler(BondIQError)
    async def handle_bondiq_error(request: Request, exc: BondIQError) -> JSONResponse:
        logger.warning(
            "Domain error handled",
            extra={
                "error_code": exc.error_code,
                "status_code": exc.status_code,
                "path": str(request.url.path),
                "details": exc.details,
            },
        )
        body = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump(mode="json"))

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled server exception",
            extra={"path": str(request.url.path)},
        )
        body = ErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            details={"exception_type": type(exc).__name__},
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(mode="json"),
        )
