"""Module 2: Bond Cash Flow Engine (QuantLib-backed contractual schedules)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import QuantLib as ql

from app.core.exceptions import InvalidInstrumentError, ValuationComputationError
from app.schemas.bond import BondInstrument, CashFlowItem, CashFlowSchedule
from app.schemas.common import (
    BusinessDayConvention,
    CompoundingFrequency,
    CouponType,
    DayCountConvention,
)
from app.valuation.conventions import (
    from_ql_date,
    quantize_money,
    to_ql_business_day_convention,
    to_ql_calendar,
    to_ql_date,
    to_ql_day_counter,
    to_ql_frequency,
)


class BondCashFlowEngine:
    """Generates deterministic contractual cash flows, stub periods, and accrued interest."""

    def build_schedule(
        self,
        instrument: BondInstrument,
        settlement_date: date,
    ) -> CashFlowSchedule:
        """Generate contractual future cash flows and accrued interest as of settlement_date."""
        self._validate_dates(instrument, settlement_date)

        if instrument.coupon_type not in (CouponType.FIXED, CouponType.ZERO_COUPON):
            raise InvalidInstrumentError(
                f"Deterministic cash flow engine supports FIXED and ZERO_COUPON bonds; received {instrument.coupon_type}.",
                details={"instrument_id": instrument.instrument_id, "coupon_type": instrument.coupon_type},
            )

        ql_dc = to_ql_day_counter(instrument.day_count)
        ql_cal = to_ql_calendar(instrument.payment_calendar)
        ql_bdc = to_ql_business_day_convention(instrument.business_day_convention)
        ql_settlement = to_ql_date(settlement_date)
        ql_issue = to_ql_date(instrument.issue_date)
        ql_maturity = to_ql_date(instrument.maturity_date)

        warnings: list[str] = []
        redemption = instrument.effective_redemption_value

        is_zero_coupon = (
            instrument.coupon_type == CouponType.ZERO_COUPON
            or instrument.frequency == CompoundingFrequency.ZERO
        )

        if is_zero_coupon:
            return self._build_zero_coupon_schedule(
                instrument=instrument,
                settlement_date=settlement_date,
                ql_dc=ql_dc,
                ql_cal=ql_cal,
                ql_settlement=ql_settlement,
                ql_issue=ql_issue,
                ql_maturity=ql_maturity,
                redemption=redemption,
                warnings=warnings,
            )

        ql_freq = to_ql_frequency(instrument.frequency)
        ql_period = ql.Period(ql_freq)

        # Keep maturity date unadjusted so no contractual payment exceeds instrument.maturity_date;
        # warn explicitly if maturity falls on a holiday under an adjusted calendar.
        if (
            instrument.business_day_convention != BusinessDayConvention.UNADJUSTED
            and not ql_cal.isBusinessDay(ql_maturity)
        ):
            warnings.append(
                f"Maturity date {instrument.maturity_date.isoformat()} is a non-business day on "
                f"{instrument.payment_calendar}; maturity payment kept on contractual maturity date "
                f"to satisfy no-payment-beyond-maturity invariant."
            )

        schedule = ql.Schedule(
            ql_issue,
            ql_maturity,
            ql_period,
            ql_cal,
            ql_bdc,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )

        schedule_dates = list(schedule)
        if len(schedule_dates) < 2:
            raise ValuationComputationError(
                "Generated schedule has fewer than two boundary dates.",
                details={"instrument_id": instrument.instrument_id},
            )

        # Reference unadjusted schedule for ACT/ACT ICMA reference period calculations
        unadjusted_schedule = ql.Schedule(
            ql_issue,
            ql_maturity,
            ql_period,
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )
        unadj_dates = list(unadjusted_schedule)

        cash_flows: list[CashFlowItem] = []
        seen_payment_dates: set[date] = set()
        accrued_interest = Decimal("0.0000")

        last_idx = len(schedule_dates) - 1
        for idx in range(1, len(schedule_dates)):
            ql_start = schedule_dates[idx - 1]
            ql_end = schedule_dates[idx]
            py_start = from_ql_date(ql_start)
            py_end = from_ql_date(ql_end)

            if py_end > instrument.maturity_date:
                raise ValuationComputationError(
                    f"Payment date {py_end} exceeds maturity date {instrument.maturity_date}.",
                    details={"instrument_id": instrument.instrument_id},
                )
            if py_end in seen_payment_dates:
                raise ValuationComputationError(
                    f"Duplicate payment date {py_end} generated after calendar adjustment.",
                    details={"instrument_id": instrument.instrument_id},
                )
            seen_payment_dates.add(py_end)

            is_stub = not schedule.isRegular(idx)
            ref_start, ref_end = self._reference_period(
                idx=idx,
                ql_start=ql_start,
                ql_end=ql_end,
                unadj_dates=unadj_dates,
                ql_period=ql_period,
                is_stub=is_stub,
            )

            # Accrued interest for the active coupon period containing settlement_date
            if ql_start <= ql_settlement < ql_end:
                accrual_yf = float(ql_dc.yearFraction(ql_start, ql_settlement, ref_start, ref_end))
                accrued_raw = float(instrument.face_value) * instrument.coupon_rate * accrual_yf
                accrued_interest = quantize_money(accrued_raw)

            # Only future cash flows strictly after settlement_date enter present value
            if ql_end <= ql_settlement:
                continue

            period_yf = float(ql_dc.yearFraction(ql_start, ql_end, ref_start, ref_end))
            coupon_raw = float(instrument.face_value) * instrument.coupon_rate * period_yf
            coupon_amt = quantize_money(coupon_raw)
            principal_amt = quantize_money(redemption) if idx == last_idx else Decimal("0.0000")
            total_amt = coupon_amt + principal_amt

            time_to_pmt = float(ql_dc.yearFraction(ql_settlement, ql_end, ref_start, ref_end))

            if is_stub:
                warnings.append(
                    f"Stub coupon period detected: {py_start.isoformat()} to {py_end.isoformat()}."
                )

            cash_flows.append(
                CashFlowItem(
                    payment_date=py_end,
                    accrual_start=py_start,
                    accrual_end=py_end,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                    total_amount=total_amt,
                    year_fraction=period_yf,
                    time_to_payment_years=time_to_pmt,
                    is_stub=is_stub,
                )
            )

        if not cash_flows:
            raise ValuationComputationError(
                "No future cash flows remain after settlement_date.",
                details={
                    "instrument_id": instrument.instrument_id,
                    "settlement_date": settlement_date.isoformat(),
                },
            )

        return CashFlowSchedule(
            instrument_id=instrument.instrument_id,
            valuation_date=settlement_date,
            day_count=instrument.day_count,
            frequency=instrument.frequency,
            business_day_convention=instrument.business_day_convention,
            payment_calendar=instrument.payment_calendar,
            accrued_interest=accrued_interest,
            cash_flows=cash_flows,
            warnings=warnings,
        )

    def _build_zero_coupon_schedule(
        self,
        *,
        instrument: BondInstrument,
        settlement_date: date,
        ql_dc: ql.DayCounter,
        ql_cal: ql.Calendar,
        ql_settlement: ql.Date,
        ql_issue: ql.Date,
        ql_maturity: ql.Date,
        redemption: Decimal,
        warnings: list[str],
    ) -> CashFlowSchedule:
        """Build single-cash-flow schedule for zero-coupon instruments."""
        if (
            instrument.business_day_convention != BusinessDayConvention.UNADJUSTED
            and not ql_cal.isBusinessDay(ql_maturity)
        ):
            warnings.append(
                f"Zero-coupon maturity {instrument.maturity_date.isoformat()} falls on a holiday; "
                f"redemption kept on contractual maturity date."
            )

        principal = quantize_money(redemption)
        yf_full = float(ql_dc.yearFraction(ql_issue, ql_maturity))
        time_to_pmt = float(ql_dc.yearFraction(ql_settlement, ql_maturity))

        return CashFlowSchedule(
            instrument_id=instrument.instrument_id,
            valuation_date=settlement_date,
            day_count=instrument.day_count,
            frequency=CompoundingFrequency.ZERO,
            business_day_convention=instrument.business_day_convention,
            payment_calendar=instrument.payment_calendar,
            accrued_interest=Decimal("0.0000"),
            cash_flows=[
                CashFlowItem(
                    payment_date=instrument.maturity_date,
                    accrual_start=instrument.issue_date,
                    accrual_end=instrument.maturity_date,
                    coupon_amount=Decimal("0.0000"),
                    principal_amount=principal,
                    total_amount=principal,
                    year_fraction=yf_full,
                    time_to_payment_years=time_to_pmt,
                    is_stub=False,
                )
            ],
            warnings=warnings,
        )

    @staticmethod
    def _reference_period(
        *,
        idx: int,
        ql_start: ql.Date,
        ql_end: ql.Date,
        unadj_dates: list[ql.Date],
        ql_period: ql.Period,
        is_stub: bool,
    ) -> tuple[ql.Date, ql.Date]:
        """Compute ICMA/ISMA notional reference period bounds for stub or regular coupons."""
        if not is_stub and idx < len(unadj_dates):
            return unadj_dates[idx - 1], unadj_dates[idx]
        if idx == 1 and idx < len(unadj_dates):
            notional_end = unadj_dates[1]
            notional_start = ql.NullCalendar().advance(notional_end, -ql_period)
            return notional_start, notional_end
        return ql_start, ql_end

    @staticmethod
    def _validate_dates(instrument: BondInstrument, settlement_date: date) -> None:
        if settlement_date < instrument.issue_date:
            raise InvalidInstrumentError(
                "settlement_date cannot precede issue_date.",
                details={
                    "issue_date": instrument.issue_date.isoformat(),
                    "settlement_date": settlement_date.isoformat(),
                },
            )
        if settlement_date >= instrument.maturity_date:
            raise InvalidInstrumentError(
                "settlement_date must be strictly before maturity_date.",
                details={
                    "settlement_date": settlement_date.isoformat(),
                    "maturity_date": instrument.maturity_date.isoformat(),
                },
            )
