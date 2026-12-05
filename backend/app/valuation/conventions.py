"""QuantLib convention adapters and Decimal settlement rounding utilities."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP

import QuantLib as ql

from app.core.exceptions import InvalidInstrumentError
from app.schemas.common import (
    BusinessDayConvention,
    CompoundingFrequency,
    CurveCompounding,
    DayCountConvention,
    PaymentCalendar,
)

SETTLEMENT_QUANT = Decimal("0.0001")
CENT_QUANT = Decimal("0.01")


def quantize_money(value: float | Decimal, precision: Decimal = SETTLEMENT_QUANT) -> Decimal:
    """Convert float or Decimal to fixed-precision Decimal using ROUND_HALF_UP."""
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return dec.quantize(precision, rounding=ROUND_HALF_UP)


def to_ql_date(d: date) -> ql.Date:
    """Convert Python datetime.date to QuantLib.Date."""
    return ql.Date(d.day, d.month, d.year)


def from_ql_date(qd: ql.Date) -> date:
    """Convert QuantLib.Date to Python datetime.date."""
    return date(qd.year(), qd.month(), qd.dayOfMonth())


def to_ql_day_counter(convention: DayCountConvention) -> ql.DayCounter:
    """Map BondIQ DayCountConvention to QuantLib DayCounter."""
    mapping: dict[DayCountConvention, ql.DayCounter] = {
        DayCountConvention.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
        DayCountConvention.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
        DayCountConvention.ACT_365: ql.Actual365Fixed(),
        DayCountConvention.ACT_360: ql.Actual360(),
        DayCountConvention.THIRTY_360: ql.Thirty360(ql.Thirty360.BondBasis),
    }
    return mapping[convention]


def to_ql_frequency(frequency: CompoundingFrequency) -> int:
    """Map BondIQ CompoundingFrequency to QuantLib frequency integer."""
    mapping: dict[CompoundingFrequency, int] = {
        CompoundingFrequency.ANNUAL: ql.Annual,
        CompoundingFrequency.SEMI_ANNUAL: ql.Semiannual,
        CompoundingFrequency.QUARTERLY: ql.Quarterly,
        CompoundingFrequency.MONTHLY: ql.Monthly,
        CompoundingFrequency.ZERO: ql.Once,
    }
    return mapping[frequency]


def periods_per_year(frequency: CompoundingFrequency | CurveCompounding) -> int | None:
    """Return integer compounding periods per year, or None for continuous/zero."""
    mapping: dict[CompoundingFrequency | CurveCompounding, int | None] = {
        CompoundingFrequency.ANNUAL: 1,
        CompoundingFrequency.SEMI_ANNUAL: 2,
        CompoundingFrequency.QUARTERLY: 4,
        CompoundingFrequency.MONTHLY: 12,
        CompoundingFrequency.ZERO: 1,
        CurveCompounding.CONTINUOUS: None,
        CurveCompounding.ANNUAL: 1,
        CurveCompounding.SEMI_ANNUAL: 2,
        CurveCompounding.QUARTERLY: 4,
    }
    if frequency not in mapping:
        raise InvalidInstrumentError(f"Unsupported compounding frequency: {frequency}")
    return mapping[frequency]


def to_ql_business_day_convention(convention: BusinessDayConvention) -> int:
    """Map BondIQ BusinessDayConvention to QuantLib constant."""
    mapping: dict[BusinessDayConvention, int] = {
        BusinessDayConvention.UNADJUSTED: ql.Unadjusted,
        BusinessDayConvention.FOLLOWING: ql.Following,
        BusinessDayConvention.MODIFIED_FOLLOWING: ql.ModifiedFollowing,
        BusinessDayConvention.PRECEDING: ql.Preceding,
        BusinessDayConvention.MODIFIED_PRECEDING: ql.ModifiedPreceding,
    }
    return mapping[convention]


def to_ql_calendar(calendar: PaymentCalendar) -> ql.Calendar:
    """Map BondIQ PaymentCalendar to QuantLib Calendar."""
    mapping: dict[PaymentCalendar, ql.Calendar] = {
        PaymentCalendar.NULL: ql.NullCalendar(),
        PaymentCalendar.INDIA_NSE: ql.India(ql.India.NSE),
        PaymentCalendar.US_GOVT: ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        PaymentCalendar.UK_LONDON: ql.UnitedKingdom(ql.UnitedKingdom.Exchange),
        PaymentCalendar.TARGET: ql.TARGET(),
    }
    return mapping[calendar]
