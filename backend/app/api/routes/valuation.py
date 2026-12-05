"""ML-driven valuation, calibrated uncertainty, and full-report API routes."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.logging import get_logger
from app.ml.spread_model import SpreadPredictionEngine
from app.schemas.valuation import (
    FullValuationReportResponse,
    ValuationPredictRequest,
    ValuationPredictResponse,
    ValuationUncertaintyResponse,
)
from app.uncertainty.calibrator import UncertaintyCalibrationEngine

logger = get_logger(__name__)

router = APIRouter(prefix="/valuation", tags=["valuation"])

_spread_engine = SpreadPredictionEngine()
_uncertainty_engine = UncertaintyCalibrationEngine(spread_engine=_spread_engine)


@router.post(
    "/predict",
    response_model=ValuationPredictResponse,
    summary="Predict illiquid bond spread, fair value, and SHAP explanations",
    description=(
        "Estimates credit & liquidity spread from bond characteristics, market snapshot, and "
        "comparable peers, adjusts the benchmark discount curve, prices deterministically via "
        "QuantLib, and returns SHAP spread contributions plus data quality warnings."
    ),
)
def predict_valuation(request: ValuationPredictRequest) -> ValuationPredictResponse:
    """Estimate fair value of an illiquid bond via ML spread + deterministic pricing."""
    result = _spread_engine.predict_valuation(request)
    logger.info(
        "ML bond valuation completed",
        extra={
            "instrument_id": result.instrument_id,
            "model_version": result.model_version,
            "predicted_spread_bps": result.predicted_spread_bps,
            "estimated_clean_price": str(result.estimated_clean_price),
        },
    )
    return result


@router.post(
    "/uncertainty",
    response_model=ValuationUncertaintyResponse,
    summary="Calibrated uncertainty intervals, bootstrap variance, OOD, and abstention",
    description=(
        "Distinguishes point prediction, bootstrap epistemic variability, finite-sample split "
        "conformal spread/price/yield intervals (80%, 90%, 95%), OOD risk, reliability status "
        "(HIGH/MEDIUM/LOW/ABSTAIN), and structured abstention reasons."
    ),
)
def valuation_uncertainty(request: ValuationPredictRequest) -> ValuationUncertaintyResponse:
    """Assess calibrated prediction intervals, OOD diagnostics, and reliability status."""
    result = _uncertainty_engine.assess_uncertainty(request)
    logger.info(
        "Uncertainty assessment completed",
        extra={
            "instrument_id": result.instrument_id,
            "reliability_status": result.reliability_status,
            "abstained": result.abstained,
            "ood_score": result.ood_assessment.ood_score,
        },
    )
    return result


@router.post(
    "/full-report",
    response_model=FullValuationReportResponse,
    summary="Complete deterministic, comparable, ML, and uncertainty valuation report",
    description=(
        "Combines risk-free QuantLib pricing, comparable peer selection, ML spread prediction "
        "with SHAP explanations, and calibrated conformal uncertainty + OOD/abstention checks."
    ),
)
def valuation_full_report(request: ValuationPredictRequest) -> FullValuationReportResponse:
    """Generate complete machine-readable valuation and uncertainty report."""
    report = _uncertainty_engine.build_full_report(request)
    logger.info(
        "Full valuation report completed",
        extra={
            "instrument_id": report.instrument_id,
            "reliability_status": report.reliability_status,
            "abstained": report.abstained,
        },
    )
    return report
