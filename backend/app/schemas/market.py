"""Market data, yield curve, and macro snapshot schemas."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.common import CurveCompounding, ExtrapolationPolicy


class YieldCurvePoint(BaseModel):
    """Single tenor point on a benchmark sovereign or OIS zero/par curve."""

    model_config = ConfigDict(frozen=True)

    tenor_years: float = Field(..., gt=0.0, le=100.0)
    rate: float = Field(..., ge=-0.05, le=1.0, description="Annualized decimal yield")


class YieldCurve(BaseModel):
    """Benchmark term structure used for risk-free discounting."""

    model_config = ConfigDict(frozen=True)

    curve_id: str = Field(..., min_length=1, max_length=64)
    version: str = Field(default="1.0.0", min_length=1, max_length=32)
    currency: str = Field(default="INR", min_length=3, max_length=3)
    as_of_date: date
    compounding: CurveCompounding = CurveCompounding.CONTINUOUS
    extrapolation_policy: ExtrapolationPolicy = ExtrapolationPolicy.RAISE
    source: str = Field(default="market_snapshot", min_length=1, max_length=64)
    points: list[YieldCurvePoint] = Field(..., min_length=2)

    @model_validator(mode="after")
    def validate_strictly_increasing_tenors(self) -> YieldCurve:
        tenors = [point.tenor_years for point in self.points]
        if tenors != sorted(tenors) or len(set(tenors)) != len(tenors):
            raise ValueError("yield curve points must have strictly increasing unique tenors")
        return self


class MarketSnapshot(BaseModel):
    """Point-in-time market context required for valuation without silent defaults."""

    model_config = ConfigDict(frozen=True)

    snapshot_id: str = Field(..., min_length=1, max_length=64)
    as_of_timestamp: datetime
    benchmark_curve: YieldCurve
    repo_rate: float | None = Field(default=None, ge=-0.05, le=1.0)
    market_volatility_index: float | None = Field(default=None, ge=0.0)
    credit_regime_indicator: str | None = None
