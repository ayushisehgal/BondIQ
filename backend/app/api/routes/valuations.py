"""End-to-end orchestrated valuation, batch prediction, and audit retrieval routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.routes.analytics import record_session_valuation
from app.core.logging import get_logger
from app.database.session import get_db, get_optional_db
from app.schemas.valuation import (
    BatchValuationRequest,
    BatchValuationResponse,
    OrchestratedValuationReport,
    ValuationPredictRequest,
)
from app.services.audit import AuditPersistenceService
from app.services.orchestrator import ValuationOrchestrator

logger = get_logger(__name__)

router = APIRouter(prefix="/valuations", tags=["valuations-orchestration"])

_orchestrator = ValuationOrchestrator()


@router.post(
    "/orchestrate",
    response_model=OrchestratedValuationReport,
    summary="Execute full 14-step illiquid bond valuation and audit persistence",
    description=(
        "Runs bond validation, market freshness check, cash flows, curve lookup, comparable "
        "selection, ML spread inference, QuantLib deterministic pricing, bootstrap & conformal "
        "intervals (80/90/95%), OOD & reliability policy, SHAP explainability, and immutable DB persistence."
    ),
)
def orchestrate_valuation(
    request: ValuationPredictRequest,
    db: Session | None = Depends(get_optional_db),
) -> OrchestratedValuationReport:
    """Execute full end-to-end BondIQ valuation workflow."""
    report = _orchestrator.execute(request, db=db)
    record_session_valuation(report)
    logger.info(
        "Orchestrated valuation completed",
        extra={
            "valuation_id": report.valuation_id,
            "instrument_id": report.instrument.instrument_id,
            "reliability_status": report.reliability_status,
            "persisted": report.persisted,
        },
    )
    return report


@router.post(
    "/batch",
    response_model=BatchValuationResponse,
    summary="Execute batch valuations across multiple bonds",
)
def batch_valuations(
    request: BatchValuationRequest,
    db: Session | None = Depends(get_optional_db),
) -> BatchValuationResponse:
    """Run orchestrated valuation across a batch of fixed-income instruments."""
    return _orchestrator.execute_batch(request, db=db)


@router.get(
    "/history/{instrument_id}",
    summary="List immutable historical valuation runs for an instrument",
)
def list_instrument_valuation_history(
    instrument_id: str,
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return historical valuation summaries across model versions for auditability."""
    return AuditPersistenceService.list_valuations_for_instrument(db, instrument_id)


@router.get(
    "/{valuation_id}",
    summary="Retrieve an immutable persisted valuation report by valuation_id",
)
def get_valuation_report(
    valuation_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Fetch a historical immutable valuation report from PostgreSQL/SQLAlchemy."""
    payload = AuditPersistenceService.get_valuation_by_id(db, valuation_id)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Valuation '{valuation_id}' not found.",
        )
    return payload
