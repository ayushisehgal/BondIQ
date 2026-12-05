"""Independent hand-calculated fixtures, day-count, curve, stub, and sensitivity tests."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

import pytest

from app.core.exceptions import CurveExtrapolationError
from app.schemas import (
    BondInstrument,
    BondPricingRequest,
    BondSensitivityRequest,
    BusinessDayConvention,
    CompoundingFrequency,
    CouponType,
    CurveCompounding,
    DayCountConvention,
    DiscountingMode,
    ExtrapolationPolicy,
    PaymentCalendar,
    YieldCurve,
    YieldCurvePoint,
)
from app.valuation.cashflows import BondCashFlowEngine
from app.valuation.deterministic import DeterministicPricingEngine


def test_hand_calculated_annual_par_bond_30_360() -> None:
    """
    Independent hand calculation:
    Face = 1000, Coupon = 8% annual, 30/360, YTM = 8% annual, Settlement = Issue = 2025-01-15, Maturity = 2027-01-15.
    CF1 = 80 at t=1 -> PV1 = 80 / 1.08 = 74.074074...
    CF2 = 1080 at t=2 -> PV2 = 1080 / 1.08^2 = 925.925926...
    Dirty = Clean = 1000.0000, Accrued = 0.0000
    D_Mac = (1*74.074074 + 2*925.925926) / 1000 = 1.9259259259...
    D_Mod = 1.9259259259 / 1.08 = 1.7832647462...
    """
    bond = BondInstrument(
        instrument_id="FIXTURE_PAR_2Y",
        issuer_id="FIXTURE_ISSUER",
        face_value=Decimal("1000.00"),
        coupon_rate=0.08,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        frequency=CompoundingFrequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360,
    )
    engine = DeterministicPricingEngine()
    res = engine.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=date(2025, 1, 15),
            discount_mode=DiscountingMode.FLAT_YIELD,
            flat_yield=0.08,
        )
    )
    assert res.dirty_price == Decimal("1000.0000")
    assert res.clean_price == Decimal("1000.0000")
    assert res.accrued_interest == Decimal("0.0000")
    assert res.ytm_pct == pytest.approx(8.0, abs=1e-9)

    expected_d_mac = (1.0 * (80.0 / 1.08) + 2.0 * (1080.0 / (1.08**2))) / 1000.0
    expected_d_mod = expected_d_mac / 1.08
    assert res.macaulay_duration == pytest.approx(expected_d_mac, rel=1e-9)
    assert res.modified_duration == pytest.approx(expected_d_mod, rel=1e-9)


def test_hand_calculated_zero_coupon_continuous_act_365() -> None:
    """
    Independent hand calculation:
    Face = 1000, ZCB, Issue = Settlement = 2025-01-01, Maturity = 2027-01-01 (730 days = 2.0y in ACT/365).
    Continuous rate r = 6%:
    PV = 1000 * exp(-0.06 * 2.0) = 886.9204367... -> 886.9204
    Macaulay = Modified Duration = 2.0, Convexity = 4.0.
    """
    zcb = BondInstrument(
        instrument_id="FIXTURE_ZCB_2Y",
        issuer_id="FIXTURE_ISSUER",
        face_value=Decimal("1000.00"),
        coupon_rate=0.0,
        coupon_type=CouponType.ZERO_COUPON,
        frequency=CompoundingFrequency.ZERO,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        day_count=DayCountConvention.ACT_365,
    )
    engine = DeterministicPricingEngine()
    res = engine.price(
        BondPricingRequest(
            instrument=zcb,
            settlement_date=date(2025, 1, 1),
            discount_mode=DiscountingMode.CONTINUOUS_ZERO,
            flat_yield=0.06,
        )
    )
    expected = round(1000.0 * math.exp(-0.12), 4)
    assert res.dirty_price == Decimal(f"{expected:.4f}")
    assert res.clean_price == res.dirty_price
    assert res.macaulay_duration == pytest.approx(2.0, abs=1e-9)
    assert res.modified_duration == pytest.approx(2.0, abs=1e-9)
    assert res.convexity == pytest.approx(4.0, abs=1e-9)


def test_hand_calculated_mid_period_accrued_interest_30_360() -> None:
    """30/360 exact mid-coupon settlement: 90 days out of 360 -> 0.25 * 6% * 1000 = 15.0000."""
    bond = BondInstrument(
        instrument_id="FIXTURE_ACCRUED",
        issuer_id="FIXTURE_ISSUER",
        face_value=Decimal("1000.00"),
        coupon_rate=0.06,
        issue_date=date(2026, 1, 1),
        maturity_date=date(2027, 1, 1),
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360,
    )
    sched = BondCashFlowEngine().build_schedule(bond, date(2026, 4, 1))
    assert sched.accrued_interest == Decimal("15.0000")


def test_all_four_day_count_conventions_exact_calendar_behavior() -> None:
    """Verify ACT/ACT, 30/360, ACT/360, and ACT/365 produce distinct exact year fractions across leap Feb."""
    # Jan 15, 2024 -> Jul 15, 2024 crosses leap Feb 29 (182 actual days; 180 in 30/360)
    results: dict[DayCountConvention, float] = {}
    cf_engine = BondCashFlowEngine()

    for dc in (
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.THIRTY_360,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365,
    ):
        bond = BondInstrument(
            instrument_id=f"DC_{dc.name}",
            issuer_id="ISSUER_DC",
            face_value=Decimal("1000.00"),
            coupon_rate=0.10,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2024, 7, 15),
            frequency=CompoundingFrequency.SEMI_ANNUAL,
            day_count=dc,
        )
        sched = cf_engine.build_schedule(bond, date(2024, 1, 15))
        results[dc] = sched.cash_flows[0].year_fraction

    assert results[DayCountConvention.THIRTY_360] == pytest.approx(180.0 / 360.0, abs=1e-12)
    assert results[DayCountConvention.ACT_360] == pytest.approx(182.0 / 360.0, abs=1e-12)
    assert results[DayCountConvention.ACT_365] == pytest.approx(182.0 / 365.0, abs=1e-12)
    assert results[DayCountConvention.ACT_ACT_ISDA] == pytest.approx(182.0 / 366.0, abs=1e-12)
    assert results[DayCountConvention.ACT_ACT_ICMA] == pytest.approx(0.5, abs=1e-12)


def test_stub_period_and_business_day_adjustment() -> None:
    """Odd start date generates a front stub; weekend coupon shifts with calendar convention."""
    bond = BondInstrument(
        instrument_id="STUB_BDC_BOND",
        issuer_id="ISSUER_STUB",
        face_value=Decimal("1000.00"),
        coupon_rate=0.08,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2026, 6, 15),  # 17 months -> 5m front stub + 6m + 6m
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        payment_calendar=PaymentCalendar.US_GOVT,
    )
    sched = BondCashFlowEngine().build_schedule(bond, date(2025, 1, 15))
    assert len(sched.cash_flows) == 3
    assert sched.cash_flows[0].is_stub is True
    assert sched.cash_flows[1].is_stub is False
    assert sched.cash_flows[2].is_stub is False
    # 2025-06-15 is a Sunday -> shifted forward to Monday 2025-06-16 on US_GOVT calendar
    assert sched.cash_flows[0].payment_date == date(2025, 6, 16)
    assert any("Stub coupon period" in w for w in sched.warnings)


def test_yield_curve_interpolation_and_extrapolation_policies() -> None:
    """Never silently extrapolate outside curve tenors: RAISE fails, *_WITH_WARNING warns."""
    bond = BondInstrument(
        instrument_id="CURVE_BOND",
        issuer_id="ISSUER_CURVE",
        face_value=Decimal("1000.00"),
        coupon_rate=0.075,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),  # 5Y maturity; first coupon at 1Y
        frequency=CompoundingFrequency.ANNUAL,
        day_count=DayCountConvention.ACT_365,
    )
    short_curve = YieldCurve(
        curve_id="IN_GSEC_SHORT",
        version="1.0.0",
        currency="INR",
        as_of_date=date(2025, 1, 15),
        compounding=CurveCompounding.CONTINUOUS,
        extrapolation_policy=ExtrapolationPolicy.RAISE,
        points=[
            YieldCurvePoint(tenor_years=1.0, rate=0.065),
            YieldCurvePoint(tenor_years=3.0, rate=0.068),  # 4Y and 5Y cash flows out of bounds
        ],
    )
    engine = DeterministicPricingEngine()
    with pytest.raises(CurveExtrapolationError):
        engine.price(
            BondPricingRequest(
                instrument=bond,
                settlement_date=date(2025, 1, 15),
                discount_mode=DiscountingMode.YIELD_CURVE,
                yield_curve=short_curve,
            )
        )

    flat_warn_curve = short_curve.model_copy(
        update={"extrapolation_policy": ExtrapolationPolicy.FLAT_WITH_WARNING}
    )
    priced = engine.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=date(2025, 1, 15),
            discount_mode=DiscountingMode.YIELD_CURVE,
            yield_curve=flat_warn_curve,
        )
    )
    assert any("Flat extrapolation applied" in w for w in priced.warnings)
    assert priced.ytm_pct > 0.0


def test_sensitivity_analysis_convexity_improves_approximation() -> None:
    """Verify +/-25 and +/-50 bps shocks and that duration+convexity beats duration alone."""
    bond = BondInstrument(
        instrument_id="SENS_BOND_10Y",
        issuer_id="ISSUER_SENS",
        face_value=Decimal("1000.00"),
        coupon_rate=0.07,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2035, 1, 15),
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365,
    )
    engine = DeterministicPricingEngine()
    sens = engine.analyze_sensitivity(
        BondSensitivityRequest(
            pricing_request=BondPricingRequest(
                instrument=bond,
                settlement_date=date(2025, 1, 15),
                discount_mode=DiscountingMode.FLAT_YIELD,
                flat_yield=0.075,
            )
        )
    )
    assert [s.shock_bps for s in sens.scenarios] == [-50.0, -25.0, 25.0, 50.0]
    for scenario in sens.scenarios:
        # Positive convexity implies actual repriced price > duration-only linear tangent
        assert scenario.actual_price_change > scenario.duration_estimated_change
        assert abs(scenario.duration_convexity_error) < abs(scenario.duration_approximation_error)
