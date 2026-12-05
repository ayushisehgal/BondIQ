"""Comparable bond search and relative-value spread estimation API routes."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.logging import get_logger
from app.schemas.valuation import ComparableSearchRequest, ComparableSearchResponse
from app.valuation.comparables import ComparableBondEngine

logger = get_logger(__name__)

router = APIRouter(prefix="/comparables", tags=["comparables"])

_comparable_engine = ComparableBondEngine()


@router.post(
    "/search",
    response_model=ComparableSearchResponse,
    summary="Search comparable liquid/semi-liquid bonds and estimate spread",
    description=(
        "Applies hard eligibility filters (currency, instrument type, seniority, maturity range, "
        "staleness, feature completeness), ranks peers via weighted normalized feature distance, "
        "and computes inverse-distance weighted spread estimates with identifiability reporting."
    ),
)
def search_comparables(request: ComparableSearchRequest) -> ComparableSearchResponse:
    """Identify comparable bonds and produce a relative-value baseline valuation."""
    response = _comparable_engine.search(request)
    logger.info(
        "Comparable bond search completed",
        extra={
            "instrument_id": response.instrument_id,
            "eligible_count": response.report.eligible_candidates_count,
            "selected_count": response.report.selected_count,
            "estimated_total_spread_bps": response.spread_estimate.estimated_total_spread_bps,
        },
    )
    return response
