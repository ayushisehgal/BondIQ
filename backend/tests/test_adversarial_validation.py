"""Adversarial scenarios and cross-engine invariant verification (Prompt 8)."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.exceptions import ModelNotTrainedError
from app.ml.spread_model import SpreadPredictionEngine
from app.schemas import (
    BondInstrument,
    BondPricingRequest,
    ComparableCandidate,
    ComparableSearchRequest,
    CompoundingFrequency,
    CouponType,
    CreditRating,
    CurveCompounding,
    DayCountConvention,
    DiscountingMode,
    ExtrapolationPolicy,
    LiquidityTier,
    MarketSnapshot,
    Seniority,
    ValuationPredictRequest,
    YieldCurve,
    YieldCurvePoint,
)
from app.services.orchestrator import ValuationOrchestrator
from app.uncertainty.calibrator import UncertaintyCalibrationEngine
from app.valuation.comparables import ComparableBondEngine
from app.valuation.deterministic import DeterministicPricingEngine


def _curve(
    *,
    currency: str = "INR",
    max_tenor: float = 20.0,
    shift_bps: float = 0.0,
    policy: ExtrapolationPolicy = ExtrapolationPolicy.FLAT_WITH_WARNING,
) -> YieldCurve:
    delta = shift_bps / 10_000.0
    pts = [
        YieldCurvePoint(tenor_years=0.25, rate=0.064 + delta),
        YieldCurvePoint(tenor_years=2.0, rate=0.066 + delta),
        YieldCurvePoint(tenor_years=5.0, rate=0.069 + delta),
        YieldCurvePoint(tenor_years=max_tenor, rate=0.072 + delta),
    ]
    return YieldCurve(
        curve_id=f"ADV_{currency}",
        version="1.0.0",
        currency=currency,
        as_of_date=date(2026, 6, 10),
        compounding=CurveCompounding.CONTINUOUS,
        extrapolation_policy=policy,
        points=pts,
    )


def _bond(
    *,
    instrument_id: str = "ADV_BOND_01",
    currency: str = "INR",
    rating: CreditRating = CreditRating.A_MINUS,
    coupon_rate: float = 0.088,
    coupon_type: CouponType = CouponType.FIXED,
    frequency: CompoundingFrequency = CompoundingFrequency.SEMI_ANNUAL,
    maturity_date: date = date(2029, 6, 10),
    liquidity_tier: LiquidityTier = LiquidityTier.ILLIQUID,
) -> BondInstrument:
    return BondInstrument(
        instrument_id=instrument_id,
        issuer_id="ISS_0001",
        issuer_name="Adversarial Test Issuer",
        sector="Infrastructure",
        currency=currency,
        issue_date=date(2023, 6, 10),
        maturity_date=maturity_date,
        face_value=Decimal("1000.00"),
        coupon_rate=coupon_rate,
        coupon_type=coupon_type,
        frequency=frequency,
        day_count=DayCountConvention.ACT_365,
        credit_rating=rating,
        seniority=Seniority.SENIOR_UNSECURED,
        liquidity_tier=liquidity_tier,
        outstanding_amount=Decimal("250000000"),
    )


def _peer(
    instrument_id: str,
    *,
    issuer_id: str = "ISS_PEER_1",
    spread: float = 190.0,
    days_stale: int = 2,
) -> ComparableCandidate:
    return ComparableCandidate(
        instrument_id=instrument_id,
        issuer_id=issuer_id,
        issuer_name=f"Peer {issuer_id}",
        sector="Infrastructure",
        currency="INR",
        coupon_type="FIXED",
        seniority="SENIOR_UNSECURED",
        credit_rating="A-",
        liquidity_tier="LIQUID",
        coupon_rate=0.086,
        time_to_maturity_years=3.0,
        modified_duration=2.55,
        observed_spread_bps=spread,
        observed_clean_price=Decimal("997.00"),
        days_since_last_trade=days_stale,
        bid_ask_spread_bps=6.0,
    )


def _orch_req(
    *,
    bond: BondInstrument | None = None,
    curve: YieldCurve | None = None,
    candidates: list[ComparableCandidate] | None = None,
    days_stale: int = 5,
    bid_ask: float = 15.0,
    trades_30d: int = 10,
    vol: float = 15.5,
) -> ValuationPredictRequest:
    b = bond or _bond()
    c = curve or _curve(currency=b.currency)
    return ValuationPredictRequest(
        instrument=b,
        valuation_date=date(2026, 6, 10),
        market_snapshot=MarketSnapshot(
            snapshot_id="ADV_SNAP",
            as_of_timestamp=datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc),
            benchmark_curve=c,
            market_volatility_index=vol,
        ),
        trade_count_30d=trades_30d,
        days_since_last_trade=days_stale,
        bid_ask_spread_bps=bid_ask,
        is_stale_observation=days_stale > 14,
        candidates=candidates if candidates is not None else [_peer("P1"), _peer("P2", issuer_id="ISS_P2")],
    )


def test_scenario_1_and_18_missing_curve_and_malformed_payloads(client: TestClient) -> None:
    # Missing benchmark_curve -> 422
    r1 = client.post(
        "/api/v1/valuations/orchestrate",
        json={"instrument": _bond().model_dump(mode="json"), "valuation_date": "2026-06-10"},
    )
    assert r1.status_code == 422

    # Malformed payload (invalid date, negative face_value) -> 422
    r2 = client.post(
        "/api/v1/bonds/price",
        json={
            "instrument": {
                "instrument_id": "BAD",
                "issue_date": "not-a-date",
                "maturity_date": "2029-01-01",
                "face_value": "-100",
                "coupon_rate": 0.08,
            },
            "settlement_date": "2026-06-10",
            "discount_mode": "FLAT_YIELD",
            "flat_yield": 0.08,
        },
    )
    assert r2.status_code == 422


def test_scenario_2_and_9_stale_observations_and_severe_liquidity_shock() -> None:
    orch = ValuationOrchestrator()
    fresh = orch.execute(
        _orch_req(
            bond=_bond(liquidity_tier=LiquidityTier.LIQUID),
            days_stale=1,
            bid_ask=5.0,
            trades_30d=45,
        )
    )
    shocked = orch.execute(
        _orch_req(
            bond=_bond(liquidity_tier=LiquidityTier.HIGHLY_ILLIQUID),
            days_stale=150,
            bid_ask=350.0,
            trades_30d=0,
            vol=38.0,
        )
    )
    assert fresh.abstained is False
    assert shocked.ood_assessment.stale_market_data is True
    assert shocked.reliability_status in ("LOW", "ABSTAIN")
    if not shocked.abstained and shocked.point_spread_bps is not None and fresh.point_spread_bps is not None:
        assert shocked.point_spread_bps > fresh.point_spread_bps


def test_scenario_3_and_8_extremely_wide_spread_and_sudden_rate_shock() -> None:
    pricing = DeterministicPricingEngine()
    bond = _bond()
    base = pricing.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=date(2026, 6, 10),
            discount_mode=DiscountingMode.YIELD_CURVE,
            yield_curve=_curve(),
            spread_bps=0.0,
        )
    )
    wide = pricing.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=date(2026, 6, 10),
            discount_mode=DiscountingMode.YIELD_CURVE,
            yield_curve=_curve(),
            spread_bps=9500.0,  # 95% spread (distressed)
        )
    )
    shock_up = pricing.price(
        BondPricingRequest(
            instrument=bond,
            settlement_date=date(2026, 6, 10),
            discount_mode=DiscountingMode.YIELD_CURVE,
            yield_curve=_curve(shift_bps=300.0),
            spread_bps=0.0,
        )
    )
    assert wide.dirty_price > Decimal("0")
    assert wide.dirty_price < base.dirty_price
    assert math.isfinite(wide.ytm_pct) and wide.ytm_pct > 90.0
    assert shock_up.dirty_price < base.dirty_price


def test_scenario_4_unexpected_rating_downgrade_widens_spread_and_lowers_price() -> None:
    orch = ValuationOrchestrator()
    aaa = orch.execute(_orch_req(bond=_bond(rating=CreditRating.AAA)))
    ccc = orch.execute(_orch_req(bond=_bond(rating=CreditRating.CCC)))
    assert aaa.point_spread_bps is not None and ccc.point_spread_bps is not None
    assert ccc.point_spread_bps > aaa.point_spread_bps
    assert ccc.clean_price is not None and aaa.clean_price is not None
    assert ccc.clean_price < aaa.clean_price


def test_scenario_5_6_7_comparables_edge_cases_and_issuer_concentration() -> None:
    orch = ValuationOrchestrator()
    # 5. No comparable bonds (in-distribution -> LOW reliability)
    no_peers = orch.execute(_orch_req(candidates=[]))
    assert no_peers.comparable_bonds == []
    assert no_peers.reliability_status == "LOW"

    # 6. Only one comparable bond
    one_peer = orch.execute(_orch_req(candidates=[_peer("SOLO_1")]))
    assert len(one_peer.comparable_bonds) == 1

    # 7. All comparable bonds from a single issuer -> explicit concentration warning
    comp_resp = ComparableBondEngine().search(
        ComparableSearchRequest(
            instrument=_bond(),
            valuation_date=date(2026, 6, 10),
            candidates=[
                _peer("SAME_ISS_1", issuer_id="ISS_CONC"),
                _peer("SAME_ISS_2", issuer_id="ISS_CONC", spread=205.0),
            ],
        )
    )
    assert any("single issuer" in w.lower() for w in comp_resp.report.warnings)


def test_scenario_10_11_12_13_unrated_unsupported_ccy_long_maturity_and_zcb() -> None:
    orch = ValuationOrchestrator()

    # 10. Unknown/UNRATED credit rating
    unrated = orch.execute(_orch_req(bond=_bond(rating=CreditRating.UNRATED)))
    assert unrated.reliability_status == "LOW"
    assert any("UNRATED" in w for w in unrated.data_quality_warnings)

    # 11. Unsupported currency -> ABSTAIN
    chf_res = orch.execute(
        _orch_req(
            bond=_bond(currency="CHF"),
            curve=_curve(currency="CHF"),
            candidates=[],
        )
    )
    assert chf_res.abstained is True
    assert chf_res.reliability_status == "ABSTAIN"
    assert chf_res.clean_price is None

    # 12. Extremely long maturity (50Y) -> triggers extrapolation warning + OOD check
    long_res = orch.execute(
        _orch_req(
            bond=_bond(maturity_date=date(2076, 6, 10)),
            curve=_curve(max_tenor=20.0, policy=ExtrapolationPolicy.FLAT_WITH_WARNING),
        )
    )
    assert long_res.ood_assessment.is_ood is True
    assert any("Flat extrapolation" in w for w in long_res.data_quality_warnings)

    # 13. Zero-coupon bond end-to-end
    zcb = _bond(
        instrument_id="ADV_ZCB_01",
        coupon_rate=0.0,
        coupon_type=CouponType.ZERO_COUPON,
        frequency=CompoundingFrequency.ZERO,
    )
    zcb_res = orch.execute(_orch_req(bond=zcb, candidates=[]))
    assert zcb_res.abstained is False
    assert zcb_res.accrued_interest == Decimal("0.0000")
    assert zcb_res.clean_price == zcb_res.dirty_price


def test_scenario_14_15_16_duplicates_corrupted_artifacts_and_empty_dataset(
    tmp_path: Path,
) -> None:
    # 14. Duplicate market observations
    comp_resp = ComparableBondEngine().search(
        ComparableSearchRequest(
            instrument=_bond(),
            valuation_date=date(2026, 6, 10),
            candidates=[
                _peer("DUP_X", days_stale=12),
                _peer("DUP_X", days_stale=1),
            ],
        )
    )
    assert comp_resp.report.duplicates_removed == 1
    assert comp_resp.comparables[0].trade_recency_days == 1

    # 15. Corrupted model artifacts -> explicit ModelNotTrainedError (HTTP 503)
    bad_dir = tmp_path / "corrupt_model"
    bad_dir.mkdir(parents=True)
    (bad_dir / "metadata.json").write_text("{corrupt-json", encoding="utf-8")
    (bad_dir / "total_spread_pipeline.joblib").write_bytes(b"corrupted-binary-payload")
    with pytest.raises(ModelNotTrainedError, match="Corrupted model metadata"):
        SpreadPredictionEngine(model_dir=bad_dir).ensure_loaded()

    (bad_dir / "metadata.json").write_text(
        json.dumps({"feature_schema_version": "1.0.0", "model_version": "bad"}),
        encoding="utf-8",
    )
    with pytest.raises(ModelNotTrainedError, match="Failed to deserialize"):
        SpreadPredictionEngine(model_dir=bad_dir).ensure_loaded()

    unc_dir = bad_dir / "uncertainty"
    unc_dir.mkdir()
    (unc_dir / "bootstrap_ensemble.joblib").write_bytes(b"bad")
    (unc_dir / "conformal_residuals.joblib").write_bytes(b"bad")
    (unc_dir / "ood_profile.joblib").write_bytes(b"bad")
    (unc_dir / "uncertainty_metadata.json").write_text("{}", encoding="utf-8")
    # Valid total_pipe won't load here; test UncertaintyCalibrationEngine directly
    with pytest.raises(ModelNotTrainedError):
        UncertaintyCalibrationEngine(model_dir=bad_dir)._ensure_loaded()

    # 16. Empty dataset CSV handled cleanly without crash
    empty_csv = tmp_path / "empty_market.csv"
    empty_csv.write_text(
        "observation_id,instrument_id,issuer_id,issuer_name,sector,currency,coupon_type,"
        "seniority,credit_rating,liquidity_tier,coupon_rate,time_to_maturity_years,"
        "modified_duration,observed_spread_bps,observed_clean_price,days_since_last_trade,"
        "bid_ask_spread_bps,observation_date\n",
        encoding="utf-8",
    )
    loaded = ComparableBondEngine.load_default_candidates(dataset_path=empty_csv)
    assert loaded == []
