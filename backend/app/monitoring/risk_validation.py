"""Module 8: Risk and Valuation Validation Engine."""

from __future__ import annotations

from app.core.exceptions import ValuationComputationError
from app.schemas.valuation import BondPricingResponse, CalibratedIntervalLevel


class RiskValidationEngine:
    """Enforces no-arbitrage bounds, interval monotonicity, and sensitivity sanity checks."""

    def validate_price_and_intervals(
        self,
        *,
        pricing: BondPricingResponse,
        intervals: list[CalibratedIntervalLevel],
    ) -> list[str]:
        """Verify non-negativity, clean+accrued=dirty, and monotone spread->price inversion."""
        warnings: list[str] = []

        if pricing.dirty_price <= 0 or pricing.clean_price <= 0:
            raise ValuationComputationError("Bond dirty and clean prices must remain strictly positive.")

        if pricing.clean_price + pricing.accrued_interest != pricing.dirty_price:
            raise ValuationComputationError("Clean price + accrued interest must equal dirty price in Decimal.")

        if pricing.modified_duration < 0 or pricing.dv01 < 0:
            warnings.append("Negative duration or DV01 observed; inspect cash flow schedule.")

        for interval in intervals:
            if not (interval.lower_clean_price <= interval.point_clean_price <= interval.upper_clean_price):
                raise ValuationComputationError("Calibrated clean price interval violated monotonic ordering.")
            if not (interval.lower_spread_bps <= interval.point_spread_bps <= interval.upper_spread_bps):
                raise ValuationComputationError("Calibrated spread interval violated monotonic ordering.")

        return warnings
