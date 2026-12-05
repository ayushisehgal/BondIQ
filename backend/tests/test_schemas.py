"""Tests for Pydantic domain schemas and financial validation invariants."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.schemas import (
    BondInstrument,
    CompoundingFrequency,
    CouponType,
    CreditRating,
    DayCountConvention,
    LiquidityTier,
    MarketSnapshot,
    Seniority,
    UncertaintyInterval,
    YieldCurve,
    YieldCurvePoint,
)


def _sample_curve() -> YieldCurve:
    return YieldCurve(
        curve_id="IN_GSEC_OIS",
        currency="INR",
        as_of_date=date(2026, 12, 1),
        points=[
            YieldCurvePoint(tenor_years=0.5, rate=0.0645),
            YieldCurvePoint(tenor_years=2.0, rate=0.0670),
            YieldCurvePoint(tenor_years=5.0, rate=0.0695),
        ],
    )


def _sample_bond() -> BondInstrument:
    return BondInstrument(
        instrument_id="INE001A07XX1",
        isin="INE001A07XX1",
        issuer_name="Sample NBFC Infra Ltd",
        sector="Financials",
        currency="INR",
        issue_date=date(2024, 6, 15),
        maturity_date=date(2029, 6, 15),
        face_value=Decimal("1000.00"),
        coupon_rate=0.0875,
        coupon_type=CouponType.FIXED,
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365,
        credit_rating=CreditRating.AA_MINUS,
        seniority=Seniority.SENIOR_SECURED,
        liquidity_tier=LiquidityTier.ILLIQUID,
    )


def test_bond_instrument_rejects_maturity_before_issue() -> None:
    with pytest.raises(ValidationError, match="maturity_date must be strictly after issue_date"):
        BondInstrument(
            instrument_id="BAD_BOND_01",
            issuer_name="Test Issuer",
            sector="Utilities",
            issue_date=date(2026, 1, 1),
            maturity_date=date(2025, 1, 1),
            face_value=Decimal("1000"),
            coupon_rate=0.08,
        )


def test_zero_coupon_bond_rejects_nonzero_coupon() -> None:
    with pytest.raises(ValidationError, match="zero-coupon bonds must have coupon_rate equal to 0.0"):
        BondInstrument(
            instrument_id="BAD_ZCB_01",
            issuer_name="Test Issuer",
            sector="Utilities",
            issue_date=date(2024, 1, 1),
            maturity_date=date(2028, 1, 1),
            face_value=Decimal("1000"),
            coupon_rate=0.05,
            coupon_type=CouponType.ZERO_COUPON,
        )


def test_yield_curve_requires_strictly_increasing_tenors() -> None:
    with pytest.raises(ValidationError, match="strictly increasing"):
        YieldCurve(
            curve_id="BAD_CURVE",
            as_of_date=date(2026, 12, 1),
            points=[
                YieldCurvePoint(tenor_years=2.0, rate=0.06),
                YieldCurvePoint(tenor_years=1.0, rate=0.05),
            ],
        )


def test_uncertainty_interval_enforces_monotonic_bounds() -> None:
    with pytest.raises(ValidationError, match="lower <= point <= upper"):
        UncertaintyInterval(
            confidence_level=0.90,
            lower_clean_price=Decimal("101.00"),
            point_clean_price=Decimal("99.50"),
            upper_clean_price=Decimal("103.00"),
            lower_spread_bps=120.0,
            point_spread_bps=150.0,
            upper_spread_bps=180.0,
            epistemic_std_bps=12.0,
            aleatoric_std_bps=18.0,
            calibration_method="split_conformal",
        )


def test_valuation_estimate_endpoint_validates_contract_and_returns_501(
    client: TestClient,
) -> None:
    bond = _sample_bond()
    snapshot = MarketSnapshot(
        snapshot_id="SNAP_2026_12_01",
        as_of_timestamp=datetime(2026, 12, 1, 10, 30, tzinfo=timezone.utc),
        benchmark_curve=_sample_curve(),
        repo_rate=0.065,
    )
    response = client.post(
        "/api/v1/valuations/estimate",
        json={
            "instrument": bond.model_dump(mode="json"),
            "valuation_date": "2026-12-01",
            "market_snapshot": snapshot.model_dump(mode="json"),
            "confidence_level": 0.90,
        },
    )
    assert response.status_code == 501
    payload = response.json()
    assert payload["error_code"] == "MODULE_NOT_IMPLEMENTED"
    assert payload["details"]["instrument_id"] == "INE001A07XX1"
