"""Tests for bootstrap uncertainty, split-conformal calibration, OOD, abstention, and APIs."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.schemas import (
    BondInstrument,
    ComparableCandidate,
    CompoundingFrequency,
    CouponType,
    CreditRating,
    DayCountConvention,
    LiquidityTier,
    MarketSnapshot,
    Seniority,
    ValuationPredictRequest,
    YieldCurve,
    YieldCurvePoint,
)
from app.uncertainty.calibrator import (
    UncertaintyCalibrationEngine,
    finite_sample_conformal_quantile,
)


def _sample_curve(currency: str = "INR") -> YieldCurve:
    return YieldCurve(
        curve_id="IN_GSEC_UNC",
        currency=currency,
        as_of_date=date(2026, 6, 10),
        points=[
            YieldCurvePoint(tenor_years=0.25, rate=0.064),
            YieldCurvePoint(tenor_years=2.0, rate=0.066),
            YieldCurvePoint(tenor_years=5.0, rate=0.069),
            YieldCurvePoint(tenor_years=15.0, rate=0.072),
        ],
    )


def _base_request(
    *,
    issuer_id: str = "ISS_0001",
    sector: str = "Infrastructure",
    coupon_rate: float = 0.088,
    coupon_type: CouponType = CouponType.FIXED,
    maturity_date: date = date(2029, 6, 10),
    is_callable: bool = False,
    market_vol: float | None = 15.5,
    days_since_last_trade: int | None = 20,
    bid_ask_spread_bps: float | None = 45.0,
    include_peer: bool = True,
) -> ValuationPredictRequest:
    bond = BondInstrument(
        instrument_id="UNC_TEST_01",
        issuer_id=issuer_id,
        issuer_name="Uncertainty Test Bond",
        sector=sector,
        currency="INR",
        issue_date=date(2023, 6, 10),
        maturity_date=maturity_date,
        face_value=Decimal("1000.00"),
        coupon_rate=coupon_rate,
        coupon_type=coupon_type,
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365,
        credit_rating=CreditRating.A_MINUS,
        seniority=Seniority.SENIOR_UNSECURED,
        liquidity_tier=LiquidityTier.ILLIQUID,
        is_callable=is_callable,
        outstanding_amount=Decimal("250000000"),
    )
    snapshot = MarketSnapshot(
        snapshot_id="SNAP_UNC_01",
        as_of_timestamp=datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc),
        benchmark_curve=_sample_curve("INR"),
        market_volatility_index=market_vol,
    )
    candidates = (
        [
            ComparableCandidate(
                instrument_id="PEER_UNC_1",
                issuer_id="ISS_0002",
                issuer_name="Peer Infra",
                sector="Infrastructure",
                currency="INR",
                coupon_type="FIXED",
                seniority="SENIOR_UNSECURED",
                credit_rating="A-",
                liquidity_tier="LIQUID",
                coupon_rate=0.086,
                time_to_maturity_years=3.0,
                modified_duration=2.55,
                observed_spread_bps=190.0,
                observed_clean_price=Decimal("997.00"),
                days_since_last_trade=2,
                bid_ask_spread_bps=6.0,
            )
        ]
        if include_peer
        else []
    )
    return ValuationPredictRequest(
        instrument=bond,
        valuation_date=date(2026, 6, 10),
        market_snapshot=snapshot,
        trade_count_30d=2,
        days_since_last_trade=days_since_last_trade,
        bid_ask_spread_bps=bid_ask_spread_bps,
        is_stale_observation=(days_since_last_trade is not None and days_since_last_trade > 14),
        candidates=candidates,
    )


def test_finite_sample_conformal_quantile_exact_rule() -> None:
    # For n_cal = 19 and coverage = 0.90: ceil(20 * 0.90) = 18 -> 18th smallest (index 17)
    residuals = np.arange(1.0, 20.0)  # [1, 2, ..., 19]
    q90 = finite_sample_conformal_quantile(residuals, 0.90)
    assert q90 == 18.0

    # For n_cal = 19 and coverage = 0.95: ceil(20 * 0.95) = 19 -> 19th smallest (index 18)
    q95 = finite_sample_conformal_quantile(residuals, 0.95)
    assert q95 == 19.0

    # Wider residual distribution -> strictly wider conformal quantile
    wider_q90 = finite_sample_conformal_quantile(residuals * 2.5, 0.90)
    assert wider_q90 > q90


def test_calibration_uses_no_test_observations() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    unc_meta_path = (
        repo_root
        / "artifacts"
        / "models"
        / "bondiq-spread-v1.0.0"
        / "uncertainty"
        / "uncertainty_metadata.json"
    )
    ml_meta_path = (
        repo_root / "artifacts" / "models" / "bondiq-spread-v1.0.0" / "metadata.json"
    )
    unc_meta = json.loads(unc_meta_path.read_text(encoding="utf-8"))
    ml_meta = json.loads(ml_meta_path.read_text(encoding="utf-8"))

    cal_dates = set(unc_meta["calibration_dates"])
    test_dates = set(ml_meta["split_methodology"]["test_dates"])
    assert unc_meta["test_set_leakage_verified"] is True
    assert cal_dates.isdisjoint(test_dates)
    assert max(cal_dates) < min(test_dates)


def test_intervals_contain_point_estimate_and_respect_inverse_price_ordering() -> None:
    engine = UncertaintyCalibrationEngine()
    res = engine.assess_uncertainty(_base_request())
    assert res.abstained is False
    assert res.point_spread_bps is not None
    assert res.point_clean_price is not None
    assert res.bootstrap_uncertainty is not None
    assert res.bootstrap_uncertainty.ensemble_size == 12
    assert len(res.conformal_intervals) == 3  # 80%, 90%, 95%

    # Monotonic widening across 80% < 90% < 95%
    widths = [lvl.upper_spread_bps - lvl.lower_spread_bps for lvl in res.conformal_intervals]
    assert widths[0] < widths[1] < widths[2]

    for lvl in res.conformal_intervals:
        assert lvl.lower_spread_bps <= lvl.point_spread_bps <= lvl.upper_spread_bps
        assert lvl.lower_clean_price <= lvl.point_clean_price <= lvl.upper_clean_price
        assert lvl.lower_dirty_price <= lvl.point_dirty_price <= lvl.upper_dirty_price
        assert lvl.lower_ytm_pct <= lvl.point_ytm_pct <= lvl.upper_ytm_pct


def test_unseen_issuer_and_unseen_sector_flagged_and_downgraded() -> None:
    engine = UncertaintyCalibrationEngine()
    res = engine.assess_uncertainty(
        _base_request(
            issuer_id="ISS_BRAND_NEW_9999",
            sector="QuantumLogistics",
            days_since_last_trade=5,
        )
    )
    assert res.abstained is False
    assert res.ood_assessment.unseen_issuer is True
    assert res.ood_assessment.unseen_sector is True
    assert res.reliability_status == "LOW"


def test_unsupported_instrument_and_severe_ood_trigger_abstention() -> None:
    engine = UncertaintyCalibrationEngine()

    # 1. Unsupported callable structure triggers ABSTAIN without fabricated price
    callable_res = engine.assess_uncertainty(_base_request(is_callable=True))
    assert callable_res.abstained is True
    assert callable_res.reliability_status == "ABSTAIN"
    assert callable_res.point_clean_price is None
    assert len(callable_res.abstention_reasons) >= 1

    # 2. Unsupported floating coupon triggers ABSTAIN
    float_res = engine.assess_uncertainty(_base_request(coupon_type=CouponType.FLOATING))
    assert float_res.abstained is True
    assert float_res.reliability_status == "ABSTAIN"
    assert float_res.point_spread_bps is None

    # 3. Severe distribution shift (extreme coupon, bid-ask, volatility, zero comparables) triggers ABSTAIN
    extreme_ood = engine.assess_uncertainty(
        _base_request(
            coupon_rate=0.45,
            market_vol=95.0,
            bid_ask_spread_bps=900.0,
            days_since_last_trade=400,
            include_peer=False,
        )
    )
    assert extreme_ood.abstained is True
    assert extreme_ood.reliability_status == "ABSTAIN"
    assert extreme_ood.point_clean_price is None
    assert len(extreme_ood.ood_assessment.out_of_range_features) >= 3


def test_repeated_uncertainty_assessments_are_reproducible() -> None:
    engine = UncertaintyCalibrationEngine()
    req = _base_request()
    run_1 = engine.assess_uncertainty(req)
    run_2 = engine.assess_uncertainty(req)

    assert run_1.point_spread_bps == run_2.point_spread_bps
    assert run_1.point_clean_price == run_2.point_clean_price
    assert run_1.bootstrap_uncertainty == run_2.bootstrap_uncertainty
    assert run_1.conformal_intervals == run_2.conformal_intervals
    assert run_1.ood_assessment == run_2.ood_assessment


def test_api_uncertainty_and_full_report_endpoints(client: TestClient) -> None:
    req = _base_request()
    unc_resp = client.post(
        "/api/v1/valuation/uncertainty",
        json=req.model_dump(mode="json"),
    )
    assert unc_resp.status_code == 200
    unc_data = unc_resp.json()
    assert unc_data["abstained"] is False
    assert unc_data["reliability_status"] in ("HIGH", "MEDIUM", "LOW")
    assert len(unc_data["conformal_intervals"]) == 3

    full_resp = client.post(
        "/api/v1/valuation/full-report",
        json=req.model_dump(mode="json"),
    )
    assert full_resp.status_code == 200
    full_data = full_resp.json()
    assert full_data["deterministic_risk_free"] is not None
    assert full_data["comparable_analysis"] is not None
    assert full_data["ml_valuation"] is not None
    assert full_data["uncertainty"]["calibration_version"] == "1.0.0"

    # Abstained full-report suppresses ML point valuation
    abstain_req = _base_request(is_callable=True)
    abstain_resp = client.post(
        "/api/v1/valuation/full-report",
        json=abstain_req.model_dump(mode="json"),
    )
    assert abstain_resp.status_code == 200
    abstain_data = abstain_resp.json()
    assert abstain_data["abstained"] is True
    assert abstain_data["reliability_status"] == "ABSTAIN"
    assert abstain_data["ml_valuation"] is None


def test_group_conditional_conformal_calibration_and_undersampled_downgrade() -> None:
    engine = UncertaintyCalibrationEngine()

    # Investment-grade liquid bond gets calibrated IG stratum interval
    ig_req = _base_request(days_since_last_trade=1, bid_ask_spread_bps=6.0)
    ig_req = ig_req.model_copy(
        update={
            "instrument": ig_req.instrument.model_copy(
                update={"credit_rating": CreditRating.AA, "liquidity_tier": LiquidityTier.LIQUID}
            ),
            "is_stale_observation": False,
        }
    )
    ig_res = engine.assess_uncertainty(ig_req)
    assert ig_res.abstained is False
    ig_90 = [iv for iv in ig_res.conformal_intervals if abs(iv.nominal_coverage - 0.90) < 1e-6][0]
    assert ig_90.calibration_sample_sufficient is True
    assert "mondrian:AAA/AA|LIQUID" == ig_90.calibration_stratum

    # High-yield + highly illiquid stratum has < 30 validation samples -> conservative fallback + LOW reliability
    hy_req = _base_request(days_since_last_trade=5, bid_ask_spread_bps=95.0)
    hy_req = hy_req.model_copy(
        update={
            "instrument": hy_req.instrument.model_copy(
                update={"credit_rating": CreditRating.BB, "liquidity_tier": LiquidityTier.HIGHLY_ILLIQUID}
            ),
            "is_stale_observation": False,
        }
    )
    hy_res = engine.assess_uncertainty(hy_req)
    assert hy_res.abstained is False
    assert hy_res.reliability_status == "LOW"
    hy_90 = [iv for iv in hy_res.conformal_intervals if abs(iv.nominal_coverage - 0.90) < 1e-6][0]
    assert hy_90.calibration_sample_sufficient is False
    assert hy_90.calibration_stratum.startswith("fallback:")
    assert hy_90.conformal_quantile_bps > ig_90.conformal_quantile_bps


def test_orchestrated_valuation_preserves_additive_spread_and_runtime_versions(
    client: TestClient,
) -> None:
    req = _base_request()
    resp = client.post("/api/v1/valuations/orchestrate", json=req.model_dump(mode="json"))
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert data["point_spread_bps"] == pytest.approx(
        data["credit_spread_bps"] + data["liquidity_spread_bps"], abs=1e-4
    )
    repo_root = Path(__file__).resolve().parents[2]
    meta = json.loads(
        (repo_root / "artifacts" / "models" / "bondiq-spread-v1.0.0" / "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert "runtime_versions" in meta
    assert meta["additive_decomposition"]["supported"] is True
