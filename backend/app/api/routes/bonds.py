"""Deterministic bond cash flow, pricing, and sensitivity API endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.logging import get_logger
from app.schemas.bond import CashFlowSchedule
from app.schemas.valuation import (
    BondCashFlowRequest,
    BondPricingRequest,
    BondPricingResponse,
    BondSensitivityRequest,
    BondSensitivityResponse,
)
from app.valuation.cashflows import BondCashFlowEngine
from app.valuation.deterministic import DeterministicPricingEngine

logger = get_logger(__name__)

router = APIRouter(prefix="/bonds", tags=["bonds"])

_cashflow_engine = BondCashFlowEngine()
_pricing_engine = DeterministicPricingEngine(cashflow_engine=_cashflow_engine)


@router.post(
    "/cashflows",
    response_model=CashFlowSchedule,
    summary="Generate contractual bond cash flow schedule",
    description=(
        "Computes exact future coupon and principal cash flows, stub periods, business-day "
        "adjustments, day-count year fractions, and accrued interest as of settlement_date."
    ),
)
def generate_cashflows(request: BondCashFlowRequest) -> CashFlowSchedule:
    """Generate contractual cash flows and accrued interest for a fixed-income instrument."""
    settlement_date = request.effective_settlement_date
    schedule = _cashflow_engine.build_schedule(request.instrument, settlement_date)
    logger.info(
        "Generated bond cash flow schedule",
        extra={
            "instrument_id": request.instrument.instrument_id,
            "settlement_date": settlement_date.isoformat(),
            "cash_flow_count": len(schedule.cash_flows),
        },
    )
    return schedule


@router.post(
    "/price",
    response_model=BondPricingResponse,
    summary="Deterministic DCF bond pricing and analytics",
    description=(
        "Prices a bond using flat yield, continuously compounded zero rate, or an interpolated "
        "benchmark yield curve. Returns clean/dirty price, accrued interest, YTM, Macaulay & "
        "modified duration, convexity, DV01, per-cash-flow PVs, and warnings."
    ),
)
def price_bond(request: BondPricingRequest) -> BondPricingResponse:
    """Execute deterministic discounted cash flow valuation."""
    result = _pricing_engine.price(request)
    logger.info(
        "Priced bond deterministically",
        extra={
            "instrument_id": result.instrument_id,
            "discount_mode": request.discount_mode,
            "dirty_price": str(result.dirty_price),
            "ytm_pct": round(result.ytm_pct, 6),
        },
    )
    return result


@router.post(
    "/sensitivity",
    response_model=BondSensitivityResponse,
    summary="Parallel yield-shock sensitivity and duration approximation comparison",
    description=(
        "Reprices the bond under parallel rate shocks (default -50, -25, +25, +50 bps) and "
        "compares exact repriced price changes against duration and duration+convexity estimates."
    ),
)
def bond_sensitivity(request: BondSensitivityRequest) -> BondSensitivityResponse:
    """Run full-repricing rate shocks and compare against duration approximations."""
    result = _pricing_engine.analyze_sensitivity(request)
    logger.info(
        "Computed bond interest-rate sensitivity",
        extra={
            "instrument_id": result.instrument_id,
            "scenario_count": len(result.scenarios),
        },
    )
    return result
