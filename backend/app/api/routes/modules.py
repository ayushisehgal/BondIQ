"""Architecture module inventory and valuation contract endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.exceptions import ModuleNotImplementedError
from app.models.domain import REGISTERED_MODULES
from app.schemas.health import ModuleReadiness
from app.schemas.valuation import ValuationRequest, ValuationResponse

router = APIRouter(tags=["architecture"])


@router.get("/modules", response_model=list[ModuleReadiness], summary="List BondIQ engine modules")
def list_modules() -> list[ModuleReadiness]:
    """Return all 10 modular monolith engines and their current implementation status."""
    return [
        ModuleReadiness(
            module_id=mod.module_id,
            name=mod.name,
            package_path=mod.package_path,
            status=mod.status,
            description=mod.description,
        )
        for mod in REGISTERED_MODULES
    ]


@router.post(
    "/valuations/estimate",
    response_model=ValuationResponse,
    summary="Estimate fair value and uncertainty (schema contract)",
)
def estimate_valuation(request: ValuationRequest) -> ValuationResponse:
    """Validate valuation input contract; pricing/ML pipeline lands in Phases 2-4."""
    raise ModuleNotImplementedError(
        "Valuation pipeline is not yet active in Phase 1 foundation.",
        details={
            "instrument_id": request.instrument.instrument_id,
            "valuation_date": request.valuation_date.isoformat(),
        },
    )
