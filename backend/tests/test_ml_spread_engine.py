"""Tests for ML spread inference, leakage guards, SHAP explanations, and /valuation/predict."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.exceptions import ModelNotTrainedError
from app.ml.features import (
    ALL_FEATURE_COLUMNS,
    LEAKAGE_FORBIDDEN_COLUMNS,
    assert_no_target_leakage,
    build_single_feature_row,
    create_chronological_issuer_splits,
    prepare_feature_frame,
)
from app.ml.spread_model import SpreadPredictionEngine
from app.schemas import (
    BondInstrument,
    ComparableCandidate,
    CompoundingFrequency,
    CreditRating,
    DayCountConvention,
    LiquidityTier,
    MarketSnapshot,
    Seniority,
    ValuationPredictRequest,
    YieldCurve,
    YieldCurvePoint,
)


def _sample_curve(currency: str = "INR") -> YieldCurve:
    return YieldCurve(
        curve_id="IN_GSEC_TEST",
        currency=currency,
        as_of_date=date(2026, 6, 10),
        points=[
            YieldCurvePoint(tenor_years=0.25, rate=0.064),
            YieldCurvePoint(tenor_years=2.0, rate=0.066),
            YieldCurvePoint(tenor_years=5.0, rate=0.069),
            YieldCurvePoint(tenor_years=10.0, rate=0.071),
        ],
    )


def _sample_request(
    *,
    rating: CreditRating = CreditRating.A_MINUS,
    sector: str = "Infrastructure",
    market_vol: float | None = 16.5,
    trade_count_30d: int | None = 1,
    days_since_last_trade: int | None = 35,
    bid_ask_spread_bps: float | None = 65.0,
) -> ValuationPredictRequest:
    bond = BondInstrument(
        instrument_id="ML_TEST_ILLIQUID_01",
        issuer_id="ISS_ML_01",
        issuer_name="ML Test Infra Ltd",
        sector=sector,
        currency="INR",
        issue_date=date(2023, 6, 10),
        maturity_date=date(2029, 6, 10),
        face_value=Decimal("1000.00"),
        coupon_rate=0.088,
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365,
        credit_rating=rating,
        seniority=Seniority.SENIOR_UNSECURED,
        liquidity_tier=LiquidityTier.ILLIQUID,
        outstanding_amount=Decimal("250000000"),
    )
    snapshot = MarketSnapshot(
        snapshot_id="SNAP_ML_01",
        as_of_timestamp=datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc),
        benchmark_curve=_sample_curve("INR"),
        market_volatility_index=market_vol,
    )
    candidates = [
        ComparableCandidate(
            instrument_id="COMP_PEER_1",
            issuer_id="ISS_PEER_1",
            issuer_name="Peer Infra 1",
            sector="Infrastructure",
            currency="INR",
            coupon_type="FIXED",
            seniority="SENIOR_UNSECURED",
            credit_rating="A-",
            liquidity_tier="LIQUID",
            coupon_rate=0.086,
            time_to_maturity_years=3.0,
            modified_duration=2.55,
            observed_spread_bps=195.0,
            observed_clean_price=Decimal("998.50"),
            days_since_last_trade=2,
            bid_ask_spread_bps=6.0,
        )
    ]
    return ValuationPredictRequest(
        instrument=bond,
        valuation_date=date(2026, 6, 10),
        market_snapshot=snapshot,
        trade_count_30d=trade_count_30d,
        days_since_last_trade=days_since_last_trade,
        bid_ask_spread_bps=bid_ask_spread_bps,
        is_stale_observation=True,
        candidates=candidates,
    )


def test_no_target_leakage_guard_rejects_forbidden_columns() -> None:
    for col in LEAKAGE_FORBIDDEN_COLUMNS:
        with pytest.raises(ValueError, match="Target leakage detected"):
            assert_no_target_leakage([*ALL_FEATURE_COLUMNS, col])


def test_chronological_and_issuer_splits_have_zero_temporal_or_unseen_issuer_leakage() -> None:
    dates = [
        "2025-01-01",
        "2025-02-01",
        "2025-03-01",
        "2025-04-01",
        "2025-05-01",
        "2025-06-01",
    ]
    issuers = [f"ISS_{i}" for i in range(6)]
    rows = [{"observation_date": d, "issuer_id": iss} for d in dates for iss in issuers]
    df = pd.DataFrame(rows)
    splits = create_chronological_issuer_splits(df, seed=42, unseen_issuer_fraction=0.33)
    assert max(splits.train_df["observation_date"]) < min(splits.val_df["observation_date"])
    assert max(splits.val_df["observation_date"]) < min(splits.test_seen_df["observation_date"])
    assert set(splits.train_df["issuer_id"]).isdisjoint(
        set(splits.test_unseen_issuer_df["issuer_id"])
    )


def test_feature_ordering_is_enforced_regardless_of_input_column_order() -> None:
    row_a = build_single_feature_row(
        coupon_rate=0.085,
        time_to_maturity_years=3.0,
        modified_duration=2.6,
        credit_rating="A-",
        benchmark_yield_pct=6.7,
        market_volatility_index=16.0,
        comparable_spread_bps=190.0,
        comparable_count=2,
        comparable_avg_distance=0.22,
        trade_count_30d=1,
        days_since_last_trade=25,
        bid_ask_spread_bps=55.0,
        outstanding_amount=2e8,
        is_stale_observation=True,
        sector="Infrastructure",
        seniority="SENIOR_UNSECURED",
        currency="INR",
        liquidity_tier="ILLIQUID",
        frequency="SEMI_ANNUAL",
    )
    # Reverse column order in raw dataframe and pass through prepare_feature_frame
    shuffled = row_a[list(reversed(row_a.columns))].copy()
    shuffled["credit_rating"] = "A-"
    shuffled["outstanding_amount"] = 2e8
    shuffled["is_stale_observation"] = True
    reordered = prepare_feature_frame(shuffled)
    assert tuple(reordered.columns) == ALL_FEATURE_COLUMNS

    engine = SpreadPredictionEngine()
    engine.ensure_loaded()
    assert engine._total_pipe is not None
    pred_1 = float(engine._total_pipe.predict(row_a)[0])
    pred_2 = float(engine._total_pipe.predict(reordered)[0])
    assert pred_1 == pytest.approx(pred_2, abs=1e-12)


def test_clean_environment_artifact_loading_and_deterministic_inference() -> None:
    engine_1 = SpreadPredictionEngine()
    engine_2 = SpreadPredictionEngine()
    req = _sample_request()

    res_1 = engine_1.predict_valuation(req)
    res_2 = engine_2.predict_valuation(req)

    assert res_1.model_version == "bondiq-spread-v1.0.0"
    assert res_1.predicted_spread_bps == res_2.predicted_spread_bps
    assert res_1.estimated_clean_price == res_2.estimated_clean_price
    assert res_1.estimated_dirty_price == res_2.estimated_dirty_price
    assert res_1.estimated_ytm_pct == res_2.estimated_ytm_pct
    assert len(res_1.factors_increasing_spread) > 0 or len(res_1.factors_decreasing_spread) > 0
    assert "causality" in res_1.shap_causality_disclaimer.lower()


def test_unknown_categories_and_missing_inputs_emit_warnings_without_crashing() -> None:
    engine = SpreadPredictionEngine()
    req = _sample_request(
        rating=CreditRating.UNRATED,
        sector="UnknownExoticSector",
        market_vol=None,
        trade_count_30d=None,
        days_since_last_trade=None,
        bid_ask_spread_bps=None,
    )
    res = engine.predict_valuation(req)
    assert res.predicted_spread_bps > 0.0
    assert res.estimated_clean_price > Decimal("0")
    joined = " | ".join(res.data_quality_warnings)
    assert "UNRATED" in joined
    assert "market_volatility_index" in joined
    assert "Missing liquidity indicators" in joined


def test_missing_model_directory_raises_explicit_error(tmp_path: Path) -> None:
    engine = SpreadPredictionEngine(model_dir=tmp_path / "nonexistent_model")
    with pytest.raises(ModelNotTrainedError):
        engine.predict_valuation(_sample_request())


def test_api_valuation_predict_endpoint_and_invalid_input_rejection(client: TestClient) -> None:
    req = _sample_request()
    response = client.post("/api/v1/valuation/predict", json=req.model_dump(mode="json"))
    assert response.status_code == 200
    data = response.json()
    assert data["model_version"] == "bondiq-spread-v1.0.0"
    assert data["predicted_spread_bps"] > 0.0
    assert float(data["estimated_clean_price"]) > 0.0
    assert len(data["comparable_bonds"]) == 1

    # Currency mismatch between instrument and benchmark_curve must be rejected (422)
    bad_payload = req.model_dump(mode="json")
    bad_payload["market_snapshot"]["benchmark_curve"]["currency"] = "USD"
    bad_resp = client.post("/api/v1/valuation/predict", json=bad_payload)
    assert bad_resp.status_code == 422


def test_temporal_isolation_blocks_future_observations_from_historical_comparables() -> None:
    from app.ml.features import (
        compute_point_in_time_comparable_features,
        enrich_splits_with_point_in_time_comparables,
    )

    repo_root = Path(__file__).resolve().parents[2]
    mkt_df = pd.read_csv(repo_root / "data" / "synthetic" / "synthetic_bonds_market.csv").head(600).copy()
    dates = sorted(mkt_df["observation_date"].astype(str).unique().tolist())
    assert len(dates) >= 4
    hist_subset = mkt_df[mkt_df["observation_date"] == dates[0]].copy()

    clean_hist = compute_point_in_time_comparable_features(
        hist_subset, candidate_pool_df=hist_subset
    )

    # Inject future adversarial observations on later dates with extreme spread 9999 bps
    future_poison = hist_subset.copy()
    future_poison["observation_date"] = dates[-1]
    future_poison["instrument_id"] = "FUTURE_POISON_" + future_poison["instrument_id"].astype(str)
    future_poison["observed_spread_bps"] = 9999.0
    future_poison["days_since_last_trade"] = 0
    mixed_pool = pd.concat([hist_subset, future_poison], ignore_index=True)

    poisoned_hist = compute_point_in_time_comparable_features(
        hist_subset, candidate_pool_df=mixed_pool
    )
    np.testing.assert_allclose(
        clean_hist["comparable_spread_bps"].to_numpy(dtype=float),
        poisoned_hist["comparable_spread_bps"].to_numpy(dtype=float),
        equal_nan=True,
    )
    assert clean_hist["comparable_count"].tolist() == poisoned_hist["comparable_count"].tolist()

    # Verify split-first enrichment isolates unseen test issuers from train/val peers
    splits = create_chronological_issuer_splits(mkt_df, seed=42)
    enriched = enrich_splits_with_point_in_time_comparables(splits)
    assert set(enriched.train_df["observation_date"]).isdisjoint(
        set(enriched.val_df["observation_date"])
    )
    assert set(enriched.val_df["observation_date"]).isdisjoint(
        set(enriched.test_seen_df["observation_date"])
    )


def test_additive_credit_and_liquidity_spread_decomposition_invariant() -> None:
    engine = SpreadPredictionEngine()
    res = engine.predict_valuation(_sample_request())
    assert res.predicted_credit_spread_bps is not None
    assert res.predicted_liquidity_spread_bps is not None
    assert res.predicted_spread_bps == pytest.approx(
        res.predicted_credit_spread_bps + res.predicted_liquidity_spread_bps,
        abs=1e-4,
    )

    # Non-identification safeguard: if dataset metadata marks decomposition unsupported, components must be None
    meta = engine.ensure_loaded()
    orig_decomp = meta.get("additive_decomposition")
    try:
        meta["additive_decomposition"] = {"supported": False}
        unident = engine.predict_valuation(_sample_request())
        assert unident.predicted_credit_spread_bps is None
        assert unident.predicted_liquidity_spread_bps is None
        assert "not statistically supported" in unident.spread_decomposition_note.lower()
    finally:
        if orig_decomp is not None:
            meta["additive_decomposition"] = orig_decomp
