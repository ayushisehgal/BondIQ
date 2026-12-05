"""Fixed-income instrument and cash flow schedule schemas."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.common import (
    BusinessDayConvention,
    CompoundingFrequency,
    CouponType,
    CreditRating,
    DayCountConvention,
    LiquidityTier,
    PaymentCalendar,
    Seniority,
)


class BondInstrument(BaseModel):
    """Canonical representation of a fixed-income security."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str = Field(..., min_length=1, max_length=64)
    isin: str | None = Field(default=None, min_length=12, max_length=12)
    issuer_id: str | None = Field(default=None, min_length=1, max_length=64)
    issuer_name: str = Field(default="Unspecified Issuer", min_length=1, max_length=128)
    sector: str = Field(default="Corporate", min_length=1, max_length=64)
    currency: str = Field(default="INR", min_length=3, max_length=3)

    issue_date: date
    settlement_date: date | None = None
    maturity_date: date
    face_value: Decimal = Field(..., gt=Decimal("0"))
    redemption_value: Decimal | None = Field(default=None, gt=Decimal("0"))
    coupon_rate: float = Field(..., ge=0.0, le=1.0, description="Annualized decimal coupon rate")
    coupon_type: CouponType = CouponType.FIXED
    frequency: CompoundingFrequency = CompoundingFrequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_365
    business_day_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    payment_calendar: PaymentCalendar = PaymentCalendar.NULL

    credit_rating: CreditRating = CreditRating.UNRATED
    seniority: Seniority = Seniority.SENIOR_UNSECURED
    liquidity_tier: LiquidityTier = LiquidityTier.ILLIQUID
    is_callable: bool = False
    is_putable: bool = False
    outstanding_amount: Decimal | None = Field(default=None, gt=Decimal("0"))

    @model_validator(mode="after")
    def validate_dates_and_coupon(self) -> BondInstrument:
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.settlement_date is not None:
            if self.settlement_date < self.issue_date:
                raise ValueError("settlement_date cannot precede issue_date")
            if self.settlement_date >= self.maturity_date:
                raise ValueError("settlement_date must be strictly before maturity_date")
        if self.coupon_type == CouponType.ZERO_COUPON and self.coupon_rate != 0.0:
            raise ValueError("zero-coupon bonds must have coupon_rate equal to 0.0")
        if self.frequency == CompoundingFrequency.ZERO and self.coupon_rate != 0.0:
            raise ValueError("ZERO frequency bonds must have coupon_rate equal to 0.0")
        return self

    @property
    def effective_redemption_value(self) -> Decimal:
        """Return explicit redemption value or par face value."""
        return self.redemption_value if self.redemption_value is not None else self.face_value


class CashFlowItem(BaseModel):
    """Single contractual principal or coupon cash flow."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    accrual_start: date
    accrual_end: date
    coupon_amount: Decimal = Field(..., ge=Decimal("0"))
    principal_amount: Decimal = Field(..., ge=Decimal("0"))
    total_amount: Decimal = Field(..., ge=Decimal("0"))
    year_fraction: float = Field(..., ge=0.0)
    time_to_payment_years: float = Field(default=0.0, ge=0.0)
    is_stub: bool = False


class CashFlowSchedule(BaseModel):
    """Complete deterministic cash flow schedule as of a settlement/valuation date."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    valuation_date: date
    day_count: DayCountConvention
    frequency: CompoundingFrequency
    business_day_convention: BusinessDayConvention
    payment_calendar: PaymentCalendar
    accrued_interest: Decimal = Field(..., ge=Decimal("0"))
    cash_flows: list[CashFlowItem]
    warnings: list[str] = Field(default_factory=list)
