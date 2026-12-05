"""Comprehensive unit, edge-case, and API tests for ComparableBondEngine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.schemas import (
    BondInstrument,
    ComparableCandidate,
    ComparableFilterConfig,
    ComparableSearchRequest,
    CompoundingFrequency,
    CreditRating,
    DayCountConvention,
    Seniority,
    YieldCurve,
    YieldCurvePoint,
)
from app.valuation.comparables import ComparableBondEngine


def _target_bond() -> BondInstrument:
    return BondInstrument(
        instrument_id="TARGET_001",
        issuer_id="ISS_TARGET",
        issuer_name="Target Corp",
        sector="Infrastructure",
        currency="INR",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),  # 4Y from 2025-01-15
        face_value=Decimal("1000.00"),
        coupon_rate=0.085,
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365,
        credit_rating=CreditRating.A,
        seniority=Seniority.SENIOR_SECURED,
    )


def _cand(
    instrument_id: str,
    *,
    issuer_id: str = "ISS_PEER",
    sector: str = "Infrastructure",
    currency: str = "INR",
    coupon_type: str = "FIXED",
    seniority: str = "SENIOR_SECURED",
    credit_rating: str = "A",
    liquidity_tier: str = "LIQUID",
    coupon_rate: float = 0.085,
    ttm: float = 4.0,
    mod_dur: float | None = 3.3,
    obs_spread: float | None = 145.0,
    days_stale: int = 2,
) -> ComparableCandidate:
    return ComparableCandidate(
        instrument_id=instrument_id,
        issuer_id=issuer_id,
        issuer_name=f"Issuer {issuer_id}",
        sector=sector,
        currency=currency,
        coupon_type=coupon_type,
        seniority=seniority,
        credit_rating=credit_rating,
        liquidity_tier=liquidity_tier,
        coupon_rate=coupon_rate,
        time_to_maturity_years=ttm,
        modified_duration=mod_dur,
        observed_spread_bps=obs_spread,
        observed_clean_price=Decimal("995.00"),
        days_since_last_trade=days_stale,
        bid_ask_spread_bps=10.0,
    )


def test_no_comparable_bonds_available() -> None:
    engine = ComparableBondEngine()
    resp = engine.search(
        ComparableSearchRequest(
            instrument=_target_bond(),
            valuation_date=date(2025, 1, 15),
            candidates=[],
        )
    )
    assert resp.comparables == []
    assert resp.spread_estimate.estimated_total_spread_bps is None
    assert resp.report.is_ood is True
    assert resp.report.selected_count == 0


def test_one_comparable_bond_reports_non_identifiable_decomposition() -> None:
    engine = ComparableBondEngine()
    resp = engine.search(
        ComparableSearchRequest(
            instrument=_target_bond(),
            valuation_date=date(2025, 1, 15),
            target_modified_duration=3.3,
            candidates=[_cand("PEER_ONLY_1", obs_spread=162.5)],
        )
    )
    assert len(resp.comparables) == 1
    assert resp.comparables[0].weight == pytest.approx(1.0)
    assert resp.spread_estimate.estimated_total_spread_bps == pytest.approx(162.5)
    assert resp.spread_estimate.decomposition_identifiable is False
    assert resp.spread_estimate.estimated_credit_spread_bps is None
    assert resp.spread_estimate.identifiability_limitation is not None


def test_identical_bonds_zero_distance_safe_inverse_weighting() -> None:
    engine = ComparableBondEngine()
    target_ttm = (date(2029, 1, 15) - date(2025, 1, 15)).days / 365.0
    # Two candidates: one exact clone of target attributes (distance = 0.0), one farther peer
    exact_clone = _cand(
        "CLONE_001",
        issuer_id="ISS_TARGET",
        obs_spread=150.0,
        ttm=target_ttm,
        mod_dur=3.3,
    )
    far_peer = _cand(
        "FAR_001",
        issuer_id="ISS_OTHER",
        credit_rating="BBB",
        ttm=7.0,
        mod_dur=5.4,
        obs_spread=240.0,
    )
    resp = engine.search(
        ComparableSearchRequest(
            instrument=_target_bond(),
            valuation_date=date(2025, 1, 15),
            target_modified_duration=3.3,
            candidates=[far_peer, exact_clone],
        )
    )
    assert resp.comparables[0].instrument_id == "CLONE_001"
    assert resp.comparables[0].distance == 0.0
    assert resp.comparables[0].similarity_score == 1.0
    assert resp.comparables[0].weight > 0.999
    assert resp.spread_estimate.estimated_total_spread_bps == pytest.approx(150.0, abs=0.2)


def test_missing_features_and_stale_observations_are_excluded() -> None:
    engine = ComparableBondEngine()
    candidates = [
        _cand("MISSING_SPREAD", obs_spread=None),
        _cand("MISSING_DUR", mod_dur=None),
        _cand("UNRATED_CAND", credit_rating="UNRATED"),
        _cand("STALE_CAND", days_stale=95),
        _cand("VALID_CAND", obs_spread=138.0, days_stale=5),
    ]
    resp = engine.search(
        ComparableSearchRequest(
            instrument=_target_bond(),
            valuation_date=date(2025, 1, 15),
            target_modified_duration=3.3,
            filters=ComparableFilterConfig(max_staleness_days=60),
            candidates=candidates,
        )
    )
    assert [c.instrument_id for c in resp.comparables] == ["VALID_CAND"]
    assert resp.report.filtered_out_reasons["missing_required_features"] == 3
    assert resp.report.filtered_out_reasons["stale_observation"] == 1


def test_hard_eligibility_constraints_cannot_be_bypassed() -> None:
    """Different currency, different seniority, and extreme maturity cannot bypass hard filters."""
    engine = ComparableBondEngine()
    candidates = [
        _cand("DIFF_CCY_CLONE", issuer_id="ISS_TARGET", currency="USD", ttm=4.0, mod_dur=3.3),
        _cand(
            "DIFF_SEN_CLONE",
            issuer_id="ISS_TARGET",
            seniority="SUBORDINATED",
            ttm=4.0,
            mod_dur=3.3,
        ),
        _cand(
            "EXTREME_MAT_CLONE",
            issuer_id="ISS_TARGET",
            ttm=25.0,
            mod_dur=13.5,
        ),
    ]
    resp = engine.search(
        ComparableSearchRequest(
            instrument=_target_bond(),
            valuation_date=date(2025, 1, 15),
            target_modified_duration=3.3,
            candidates=candidates,
        )
    )
    assert resp.comparables == []
    assert resp.report.filtered_out_reasons["currency_mismatch"] == 1
    assert resp.report.filtered_out_reasons["seniority_mismatch"] == 1
    assert resp.report.filtered_out_reasons["maturity_out_of_range"] == 1


def test_duplicate_records_deduplicated_and_ood_detected() -> None:
    engine = ComparableBondEngine()
    candidates = [
        _cand("DUP_01", obs_spread=140.0, days_stale=10),
        _cand("DUP_01", obs_spread=142.0, days_stale=2),  # Fresher duplicate kept
        _cand(
            "OOD_DISTANT_PEER",
            credit_rating="CCC",
            sector="RealEstate",
            coupon_rate=0.18,
            ttm=8.8,
            mod_dur=7.5,
            obs_spread=650.0,
        ),
    ]
    # First verify dedupe keeps freshest DUP_01
    resp_dedup = engine.search(
        ComparableSearchRequest(
            instrument=_target_bond(),
            valuation_date=date(2025, 1, 15),
            target_modified_duration=3.3,
            candidates=candidates,
        )
    )
    assert resp_dedup.report.duplicates_removed == 1
    assert resp_dedup.comparables[0].instrument_id == "DUP_01"
    assert resp_dedup.comparables[0].trade_recency_days == 2

    # Verify OOD detection when only distant peer exists
    resp_ood = engine.search(
        ComparableSearchRequest(
            instrument=_target_bond(),
            valuation_date=date(2025, 1, 15),
            target_modified_duration=3.3,
            filters=ComparableFilterConfig(ood_distance_threshold=0.5),
            candidates=[candidates[2]],
        )
    )
    assert resp_ood.report.is_ood is True
    assert any("Out-of-distribution" in w for w in resp_ood.report.warnings)


def test_cross_tier_peers_identify_credit_and_liquidity_premium_with_baseline_price() -> None:
    engine = ComparableBondEngine()
    curve = YieldCurve(
        curve_id="IN_BENCH",
        currency="INR",
        as_of_date=date(2025, 1, 15),
        points=[
            YieldCurvePoint(tenor_years=0.25, rate=0.064),
            YieldCurvePoint(tenor_years=5.0, rate=0.068),
        ],
    )
    candidates = [
        _cand("LIQ_1", liquidity_tier="LIQUID", obs_spread=120.0),
        _cand("ILLIQ_1", liquidity_tier="ILLIQUID", obs_spread=190.0),
    ]
    resp = engine.search(
        ComparableSearchRequest(
            instrument=_target_bond(),
            valuation_date=date(2025, 1, 15),
            benchmark_curve=curve,
            candidates=candidates,
        )
    )
    assert resp.spread_estimate.decomposition_identifiable is True
    assert resp.spread_estimate.estimated_credit_spread_bps == pytest.approx(120.0, abs=1e-4)
    assert resp.spread_estimate.estimated_liquidity_premium_bps == pytest.approx(70.0, abs=1e-4)
    assert resp.spread_estimate.baseline_clean_price is not None
    assert resp.spread_estimate.baseline_clean_price > Decimal("0")


def test_api_comparables_search_endpoint(client: TestClient) -> None:
    payload = {
        "instrument": {
            "instrument_id": "API_TARGET_01",
            "issuer_id": "ISS_API",
            "issuer_name": "API Target Issuer",
            "sector": "Financials",
            "currency": "INR",
            "issue_date": "2024-06-15",
            "maturity_date": "2029-06-15",
            "face_value": "1000.00",
            "coupon_rate": 0.085,
            "frequency": "SEMI_ANNUAL",
            "day_count": "ACT/365",
            "credit_rating": "AA-",
            "seniority": "SENIOR_SECURED",
        },
        "valuation_date": "2025-06-15",
        "top_k": 3,
        "flat_benchmark_yield": 0.066,
        "candidates": [
            {
                "instrument_id": "PEER_A",
                "issuer_id": "ISS_P1",
                "issuer_name": "Peer A",
                "sector": "Financials",
                "currency": "INR",
                "coupon_type": "FIXED",
                "seniority": "SENIOR_SECURED",
                "credit_rating": "AA-",
                "liquidity_tier": "LIQUID",
                "coupon_rate": 0.084,
                "time_to_maturity_years": 4.0,
                "modified_duration": 3.3,
                "observed_spread_bps": 115.0,
                "observed_clean_price": "1002.10",
                "days_since_last_trade": 1,
            },
            {
                "instrument_id": "PEER_USD_BLOCKED",
                "issuer_id": "ISS_P2",
                "issuer_name": "Peer USD",
                "sector": "Financials",
                "currency": "USD",
                "coupon_type": "FIXED",
                "seniority": "SENIOR_SECURED",
                "credit_rating": "AA-",
                "liquidity_tier": "LIQUID",
                "coupon_rate": 0.085,
                "time_to_maturity_years": 4.0,
                "modified_duration": 3.3,
                "observed_spread_bps": 90.0,
                "days_since_last_trade": 1,
            },
        ],
    }
    response = client.post("/api/v1/comparables/search", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["comparables"]) == 1
    assert data["comparables"][0]["instrument_id"] == "PEER_A"
    assert data["spread_estimate"]["estimated_total_spread_bps"] == pytest.approx(115.0)
    assert data["spread_estimate"]["baseline_clean_price"] is not None


def test_api_comparables_search_against_generated_synthetic_dataset(client: TestClient) -> None:
    response = client.post(
        "/api/v1/comparables/search",
        json={
            "instrument": {
                "instrument_id": "SYNTH_PROBE_TARGET",
                "issuer_id": "ISS_PROBE",
                "issuer_name": "Probe Infra Corp",
                "sector": "Infrastructure",
                "currency": "INR",
                "issue_date": "2023-06-10",
                "maturity_date": "2029-06-10",
                "face_value": "1000.00",
                "coupon_rate": 0.088,
                "frequency": "SEMI_ANNUAL",
                "day_count": "ACT/365",
                "credit_rating": "A-",
                "seniority": "SENIOR_UNSECURED",
            },
            "valuation_date": "2026-06-10",
            "top_k": 5,
            "flat_benchmark_yield": 0.066,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["comparables"]) == 5
    assert all(c["currency"] == "INR" for c in data["comparables"])
    assert all(c["seniority"] == "SENIOR_UNSECURED" for c in data["comparables"])
    assert data["spread_estimate"]["estimated_total_spread_bps"] > 0.0
    assert data["spread_estimate"]["baseline_clean_price"] is not None
