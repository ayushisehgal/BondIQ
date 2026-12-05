"""Automated quantitative invariant tests for BondIQ deterministic pricing."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.core.exceptions import InvalidInstrumentError
from app.schemas import (
    BondInstrument,
    BondPricingRequest,
    CompoundingFrequency,
    CouponType,
    DayCountConvention,
    DiscountingMode,
)
from app.valuation.cashflows import BondCashFlowEngine
from app.valuation.deterministic import DeterministicPricingEngine


def _make_bond(
    *,
    instrument_id: str = "INV_BOND_01",
    issue_date: date = date(2025, 1, 15),
    maturity_date: date = date(2030, 1, 15),
    coupon_rate: float = 0.08,
    frequency: CompoundingFrequency = CompoundingFrequency.SEMI_ANNUAL,
    coupon_type: CouponType = CouponType.FIXED,
    day_count: DayCountConvention = DayCountConvention.ACT_365,
    face_value: Decimal = Decimal("1000.00"),
    redemption_value: Decimal | None = None,
) -> BondInstrument:
    return BondInstrument(
        instrument_id=instrument_id,
        issuer_id="ISSUER_TEST",
        issuer_name="Test Issuer",
        face_value=face_value,
        redemption_value=redemption_value,
        coupon_rate=coupon_rate,
        issue_date=issue_date,
        maturity_date=maturity_date,
        frequency=frequency,
        coupon_type=coupon_type,
        day_count=day_count,
    )


def test_invariant_1_positive_cashflows_and_dfs_give_positive_pvs() -> None:
    engine = DeterministicPricingEngine()
    bond = _make_bond()
    res = engine.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=date(2025, 4, 1),
            discount_mode=DiscountingMode.FLAT_YIELD,
            flat_yield=0.075,
        )
    )
    assert res.dirty_price > Decimal("0")
    assert res.clean_price > Decimal("0")
    for item in res.discounted_cash_flows:
        assert item.cash_flow.total_amount > Decimal("0")
        assert item.discount_factor > 0.0
        assert item.present_value > Decimal("0")


def test_invariant_2_and_3_higher_discount_rate_strictly_lowers_price() -> None:
    engine = DeterministicPricingEngine()
    bond = _make_bond()
    yields = [0.02, 0.05, 0.08, 0.12, 0.18]
    prices = [
        engine.price(
            BondPricingRequest(
                instrument=bond,
                settlement_date=date(2025, 1, 15),
                discount_mode=DiscountingMode.FLAT_YIELD,
                flat_yield=y,
            )
        ).dirty_price
        for y in yields
    ]
    for earlier, later in zip(prices, prices[1:]):
        assert later < earlier


def test_invariant_4_longer_maturity_increases_duration_for_comparable_bonds() -> None:
    engine = DeterministicPricingEngine()
    settlement = date(2025, 1, 15)
    short_bond = _make_bond(instrument_id="SHORT_2Y", maturity_date=date(2027, 1, 15))
    mid_bond = _make_bond(instrument_id="MID_5Y", maturity_date=date(2030, 1, 15))
    long_bond = _make_bond(instrument_id="LONG_10Y", maturity_date=date(2035, 1, 15))

    durs = [
        engine.price(
            BondPricingRequest(
                instrument=b,
                settlement_date=settlement,
                discount_mode=DiscountingMode.FLAT_YIELD,
                flat_yield=0.08,
            )
        ).modified_duration
        for b in (short_bond, mid_bond, long_bond)
    ]
    assert durs[0] < durs[1] < durs[2]


def test_invariant_5_clean_plus_accrued_equals_dirty_exact_decimal() -> None:
    engine = DeterministicPricingEngine()
    bond = _make_bond(day_count=DayCountConvention.ACT_ACT_ICMA)
    res = engine.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=date(2025, 4, 17),
            discount_mode=DiscountingMode.FLAT_YIELD,
            flat_yield=0.0725,
        )
    )
    assert res.accrued_interest > Decimal("0")
    assert res.clean_price + res.accrued_interest == res.dirty_price


def test_invariant_6_no_duplicate_payment_dates() -> None:
    cf_engine = BondCashFlowEngine()
    for freq in (
        CompoundingFrequency.ANNUAL,
        CompoundingFrequency.SEMI_ANNUAL,
        CompoundingFrequency.QUARTERLY,
    ):
        bond = _make_bond(frequency=freq)
        sched = cf_engine.build_schedule(bond, date(2025, 2, 1))
        dates = [cf.payment_date for cf in sched.cash_flows]
        assert len(dates) == len(set(dates))
        assert dates == sorted(dates)
        assert all(d <= bond.maturity_date for d in dates)


def test_invariant_7_zero_coupon_bond_has_no_intermediate_coupons() -> None:
    cf_engine = BondCashFlowEngine()
    zcb = _make_bond(
        instrument_id="ZCB_01",
        coupon_rate=0.0,
        coupon_type=CouponType.ZERO_COUPON,
        frequency=CompoundingFrequency.ZERO,
    )
    sched = cf_engine.build_schedule(zcb, date(2025, 3, 1))
    assert len(sched.cash_flows) == 1
    assert sched.accrued_interest == Decimal("0.0000")
    assert sched.cash_flows[0].coupon_amount == Decimal("0.0000")
    assert sched.cash_flows[0].payment_date == zcb.maturity_date


def test_invariant_8_maturity_payment_includes_principal_redemption() -> None:
    cf_engine = BondCashFlowEngine()
    bond = _make_bond(face_value=Decimal("1000.00"), redemption_value=Decimal("1050.00"))
    sched = cf_engine.build_schedule(bond, date(2025, 1, 15))
    final_cf = sched.cash_flows[-1]
    assert final_cf.payment_date == bond.maturity_date
    assert final_cf.principal_amount == Decimal("1050.0000")
    assert final_cf.total_amount == final_cf.coupon_amount + Decimal("1050.0000")
    for intermediate in sched.cash_flows[:-1]:
        assert intermediate.principal_amount == Decimal("0.0000")


def test_invariant_9_invalid_dates_and_frequencies_are_rejected() -> None:
    with pytest.raises(ValidationError):
        _make_bond(issue_date=date(2026, 1, 1), maturity_date=date(2025, 1, 1))

    with pytest.raises(ValidationError):
        _make_bond(frequency=CompoundingFrequency.ZERO, coupon_rate=0.05)

    cf_engine = BondCashFlowEngine()
    valid_bond = _make_bond()
    with pytest.raises(InvalidInstrumentError):
        cf_engine.build_schedule(valid_bond, date(2024, 12, 31))
    with pytest.raises(InvalidInstrumentError):
        cf_engine.build_schedule(valid_bond, date(2030, 1, 15))


def test_invariant_10_deterministic_reproducibility() -> None:
    engine = DeterministicPricingEngine()
    req = BondPricingRequest(
        instrument=_make_bond(frequency=CompoundingFrequency.QUARTERLY),
        settlement_date=date(2025, 5, 10),
        discount_mode=DiscountingMode.FLAT_YIELD,
        flat_yield=0.0835,
    )
    run_1 = engine.price(req)
    run_2 = engine.price(req)
    assert run_1.clean_price == run_2.clean_price
    assert run_1.dirty_price == run_2.dirty_price
    assert run_1.accrued_interest == run_2.accrued_interest
    assert run_1.ytm_pct == run_2.ytm_pct
    assert run_1.modified_duration == run_2.modified_duration
    assert run_1.convexity == run_2.convexity
    assert run_1.dv01 == run_2.dv01


def test_invariant_11_higher_spread_strictly_lowers_curve_priced_bond() -> None:
    from app.schemas import CurveCompounding, ExtrapolationPolicy, YieldCurve, YieldCurvePoint

    curve = YieldCurve(
        curve_id="INV_CURVE",
        version="1.0.0",
        currency="INR",
        as_of_date=date(2025, 1, 15),
        compounding=CurveCompounding.CONTINUOUS,
        extrapolation_policy=ExtrapolationPolicy.FLAT_WITH_WARNING,
        points=[
            YieldCurvePoint(tenor_years=0.25, rate=0.062),
            YieldCurvePoint(tenor_years=2.0, rate=0.065),
            YieldCurvePoint(tenor_years=5.0, rate=0.068),
            YieldCurvePoint(tenor_years=10.0, rate=0.070),
        ],
    )
    engine = DeterministicPricingEngine()
    bond = _make_bond()
    spreads = [0.0, 75.0, 200.0, 450.0, 900.0]
    priced = [
        engine.price(
            BondPricingRequest(
                instrument=bond,
                settlement_date=date(2025, 4, 15),
                discount_mode=DiscountingMode.YIELD_CURVE,
                yield_curve=curve,
                spread_bps=s,
            )
        )
        for s in spreads
    ]
    for prev_res, next_res in zip(priced, priced[1:]):
        assert next_res.dirty_price < prev_res.dirty_price
        assert next_res.clean_price < prev_res.clean_price
        assert next_res.ytm_pct > prev_res.ytm_pct


def test_invariant_12_duration_dv01_convexity_match_finite_difference_repricing() -> None:
    engine = DeterministicPricingEngine()
    bond = _make_bond(maturity_date=date(2035, 1, 15))
    settlement = date(2025, 4, 15)
    base_y = 0.08

    base = engine.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=settlement,
            discount_mode=DiscountingMode.FLAT_YIELD,
            flat_yield=base_y,
        )
    )
    dr = 1e-4  # 1 bp
    up = engine.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=settlement,
            discount_mode=DiscountingMode.FLAT_YIELD,
            flat_yield=base_y + dr,
        )
    )
    down = engine.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=settlement,
            discount_mode=DiscountingMode.FLAT_YIELD,
            flat_yield=base_y - dr,
        )
    )

    p0 = float(base.dirty_price)
    p_up = float(up.dirty_price)
    p_down = float(down.dirty_price)

    fd_mod_dur = (p_down - p_up) / (2.0 * dr * p0)
    fd_dv01 = (p_down - p_up) / 2.0

    # Use 50 bps step for second derivative on 0.0001-quantized Decimal dirty prices
    dr_conv = 5e-3
    up_c = engine.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=settlement,
            discount_mode=DiscountingMode.FLAT_YIELD,
            flat_yield=base_y + dr_conv,
        )
    )
    down_c = engine.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=settlement,
            discount_mode=DiscountingMode.FLAT_YIELD,
            flat_yield=base_y - dr_conv,
        )
    )
    fd_convexity = (float(up_c.dirty_price) + float(down_c.dirty_price) - 2.0 * p0) / (
        p0 * (dr_conv**2)
    )

    assert base.modified_duration == pytest.approx(fd_mod_dur, rel=1e-4)
    assert base.dv01 == pytest.approx(fd_dv01, rel=1e-3)
    assert base.convexity == pytest.approx(fd_convexity, rel=1e-3)


def test_invariant_13_quantlib_fixed_rate_bond_parity_across_conventions() -> None:
    import QuantLib as ql

    settlement = date(2025, 3, 10)
    issue = date(2024, 1, 15)
    maturity = date(2029, 1, 15)
    ql.Settings.instance().evaluationDate = ql.Date(settlement.day, settlement.month, settlement.year)

    cases = [
        (DayCountConvention.ACT_ACT_ICMA, ql.ActualActual(ql.ActualActual.ISMA)),
        (DayCountConvention.THIRTY_360, ql.Thirty360(ql.Thirty360.BondBasis)),
        (DayCountConvention.ACT_365, ql.Actual365Fixed()),
    ]
    engine = DeterministicPricingEngine()
    for dc_enum, ql_dc in cases:
        bond = _make_bond(
            instrument_id=f"QL_PARITY_{dc_enum.name}",
            face_value=Decimal("100.00"),
            coupon_rate=0.05,
            issue_date=issue,
            maturity_date=maturity,
            frequency=CompoundingFrequency.SEMI_ANNUAL,
            day_count=dc_enum,
        )
        res = engine.price(
            BondPricingRequest(
                instrument=bond,
                settlement_date=settlement,
                discount_mode=DiscountingMode.FLAT_YIELD,
                flat_yield=0.06,
            )
        )
        sched = ql.Schedule(
            ql.Date(issue.day, issue.month, issue.year),
            ql.Date(maturity.day, maturity.month, maturity.year),
            ql.Period(ql.Semiannual),
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )
        ql_bond = ql.FixedRateBond(0, 100.0, sched, [0.05], ql_dc)
        ql_dirty = ql_bond.dirtyPrice(0.06, ql_dc, ql.Compounded, ql.Semiannual)
        ql_clean = ql_bond.cleanPrice(0.06, ql_dc, ql.Compounded, ql.Semiannual)
        ql_accr = ql_bond.accruedAmount()

        assert float(res.dirty_price) == pytest.approx(ql_dirty, abs=5e-4)
        assert float(res.clean_price) == pytest.approx(ql_clean, abs=5e-4)
        assert float(res.accrued_interest) == pytest.approx(ql_accr, abs=5e-4)
