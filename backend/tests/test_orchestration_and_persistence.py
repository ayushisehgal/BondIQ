"""End-to-end tests for 14-step orchestration, SQLAlchemy persistence, immutability, batch, and readiness."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.database.base import Base
from app.database.session import get_engine, get_session_factory
from app.main import create_app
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


def _sample_curve() -> YieldCurve:
    return YieldCurve(
        curve_id="IN_GSEC_ORCH",
        version="1.0.0",
        currency="INR",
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
    instrument_id: str = "ORCH_BOND_001",
    is_callable: bool = False,
) -> ValuationPredictRequest:
    bond = BondInstrument(
        instrument_id=instrument_id,
        issuer_id="ISS_0001",
        issuer_name="Orchestration Infra Ltd",
        sector="Infrastructure",
        currency="INR",
        issue_date=date(2023, 6, 10),
        maturity_date=date(2029, 6, 10),
        face_value=Decimal("1000.00"),
        coupon_rate=0.088,
        coupon_type=CouponType.FIXED,
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365,
        credit_rating=CreditRating.A_MINUS,
        seniority=Seniority.SENIOR_UNSECURED,
        liquidity_tier=LiquidityTier.ILLIQUID,
        is_callable=is_callable,
        outstanding_amount=Decimal("250000000"),
    )
    snapshot = MarketSnapshot(
        snapshot_id="SNAP_ORCH_01",
        as_of_timestamp=datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc),
        benchmark_curve=_sample_curve(),
        market_volatility_index=15.5,
    )
    candidates = [
        ComparableCandidate(
            instrument_id="ORCH_PEER_1",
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
    return ValuationPredictRequest(
        instrument=bond,
        valuation_date=date(2026, 6, 10),
        market_snapshot=snapshot,
        trade_count_30d=2,
        days_since_last_trade=20,
        bid_ask_spread_bps=45.0,
        is_stale_observation=True,
        candidates=candidates,
    )


def test_readiness_model_status_and_request_id_propagation(client: TestClient) -> None:
    ready_resp = client.get("/api/v1/ready", headers={"X-Request-ID": "req-probe-123"})
    assert ready_resp.status_code == 200
    assert ready_resp.headers["X-Request-ID"] == "req-probe-123"
    ready_data = ready_resp.json()
    assert ready_data["ready"] is True
    assert ready_data["model_ready"] is True
    assert ready_data["model_version"] == "bondiq-spread-v1.0.0"

    models_resp = client.get("/api/v1/models/status")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    assert models_data["feature_schema_version"] == "1.0.0"
    assert models_data["calibrator_version"] == "1.0.0"


def test_end_to_end_orchestration_persistence_and_immutability(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    db_file = tmp_path / "bondiq_audit_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")  # type: ignore[attr-defined]
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()

    engine = get_engine()
    assert engine is not None
    Base.metadata.create_all(bind=engine)

    app = create_app()
    try:
        with TestClient(app) as db_client:
            req = _sample_request(instrument_id="IMMUT_BOND_01")
            resp_1 = db_client.post(
                "/api/v1/valuations/orchestrate",
                json=req.model_dump(mode="json"),
                headers={"X-Request-ID": "audit-req-001"},
            )
            assert resp_1.status_code == 200
            assert resp_1.headers["X-Request-ID"] == "audit-req-001"
            data_1 = resp_1.json()

            assert data_1["persisted"] is True
            assert data_1["abstained"] is False
            assert data_1["request_id"] == "audit-req-001"
            assert data_1["model_version"] == "bondiq-spread-v1.0.0"
            assert data_1["calibrator_version"] == "1.0.0"
            assert len(data_1["prediction_intervals"]) == 3
            assert [lvl["nominal_coverage"] for lvl in data_1["prediction_intervals"]] == [
                0.8,
                0.9,
                0.95,
            ]
            assert "regime_90pct_summary" in data_1["calibration_statistics"]
            assert data_1["explainability"] is not None

            # Run a second valuation for the same bond -> creates NEW valuation_id (never overwrites)
            resp_2 = db_client.post(
                "/api/v1/valuations/orchestrate",
                json=req.model_dump(mode="json"),
            )
            assert resp_2.status_code == 200
            data_2 = resp_2.json()
            assert data_2["valuation_id"] != data_1["valuation_id"]
            assert data_2["input_snapshot_sha256"] == data_1["input_snapshot_sha256"]

            # Retrieve first valuation immutably by valuation_id
            get_1 = db_client.get(f"/api/v1/valuations/{data_1['valuation_id']}")
            assert get_1.status_code == 200
            assert get_1.json()["valuation_id"] == data_1["valuation_id"]
            assert get_1.json()["clean_price"] == data_1["clean_price"]

            # List historical runs for instrument
            hist = db_client.get("/api/v1/valuations/history/IMMUT_BOND_01")
            assert hist.status_code == 200
            assert len(hist.json()) == 2
    finally:
        engine.dispose()
        get_settings.cache_clear()
        get_engine.cache_clear()
        get_session_factory.cache_clear()


def test_batch_valuation_mixed_normal_and_abstained(client: TestClient) -> None:
    normal = _sample_request(instrument_id="BATCH_NORM_1")
    abstain = _sample_request(instrument_id="BATCH_CALL_2", is_callable=True)

    resp = client.post(
        "/api/v1/valuations/batch",
        json={
            "items": [
                normal.model_dump(mode="json"),
                abstain.model_dump(mode="json"),
            ]
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_items"] == 2
    assert data["succeeded_count"] == 1
    assert data["abstained_count"] == 1
    assert data["reports"][0]["abstained"] is False
    assert data["reports"][1]["abstained"] is True
    assert data["reports"][1]["clean_price"] is None


def test_dashboard_analytics_endpoint_returns_real_calibration_and_curves(
    client: TestClient,
) -> None:
    resp = client.get("/api/v1/analytics/dashboard")
    assert resp.status_code == 200
    data = resp.json()
    assert "kpis" in data
    assert len(data["credit_spread_distribution"]) > 0
    assert len(data["global_shap_importance"]) > 0
    assert "INR" in data["yield_curves"]
    assert "regimes" in data["calibration_diagnostics"]


def test_request_id_sanitization_batch_persistence_and_duplicate_conflict(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    db_file = tmp_path / "bondiq_audit_hardening.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")  # type: ignore[attr-defined]
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()

    engine = get_engine()
    assert engine is not None
    Base.metadata.create_all(bind=engine)

    app = create_app()
    try:
        with TestClient(app) as db_client:
            req_a = _sample_request(instrument_id="HARDEN_BOND_A")
            req_b = _sample_request(instrument_id="HARDEN_BOND_B")

            # 1. Oversized & unsafe X-Request-ID must be replaced with a 36-char UUID (never DB truncation)
            oversized = "X" * 80
            resp_over = db_client.post(
                "/api/v1/valuations/orchestrate",
                json=req_a.model_dump(mode="json"),
                headers={"X-Request-ID": oversized},
            )
            assert resp_over.status_code == 200
            over_data = resp_over.json()
            assert over_data["persisted"] is True
            assert len(over_data["request_id"]) == 36
            assert over_data["request_id"] != oversized

            # 2. Same X-Request-ID with identical payload replays idempotently (new valuation_id)
            replay_1 = db_client.post(
                "/api/v1/valuations/orchestrate",
                json=req_a.model_dump(mode="json"),
                headers={"X-Request-ID": "idemp-req-001"},
            )
            replay_2 = db_client.post(
                "/api/v1/valuations/orchestrate",
                json=req_a.model_dump(mode="json"),
                headers={"X-Request-ID": "idemp-req-001"},
            )
            assert replay_1.status_code == 200
            assert replay_2.status_code == 200
            assert replay_2.json()["valuation_id"] != replay_1.json()["valuation_id"]

            # 3. Same X-Request-ID with a DIFFERENT payload returns structured 409 conflict
            conflict = db_client.post(
                "/api/v1/valuations/orchestrate",
                json=req_b.model_dump(mode="json"),
                headers={"X-Request-ID": "idemp-req-001"},
            )
            assert conflict.status_code == 409
            assert conflict.json()["error_code"] == "DUPLICATE_REQUEST_ID"

            # 4. Persisted batch valuation succeeds with unique per-item request_id PKs
            batch_resp = db_client.post(
                "/api/v1/valuations/batch",
                json={"items": [req_a.model_dump(mode="json"), req_b.model_dump(mode="json")]},
                headers={"X-Request-ID": "batch-req-001"},
            )
            assert batch_resp.status_code == 200
            batch_data = batch_resp.json()
            assert batch_data["total_items"] == 2
            assert batch_data["reports"][0]["persisted"] is True
            assert batch_data["reports"][1]["persisted"] is True
            assert batch_data["reports"][0]["request_id"] != batch_data["reports"][1]["request_id"]
    finally:
        engine.dispose()
        get_settings.cache_clear()
        get_engine.cache_clear()
        get_session_factory.cache_clear()


def test_future_market_snapshot_lookahead_triggers_abstention(client: TestClient) -> None:
    base_req = _sample_request(instrument_id="LOOKAHEAD_BOND")
    future_snap = base_req.market_snapshot.model_copy(
        update={"as_of_timestamp": datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)}
    )
    future_req = base_req.model_copy(update={"market_snapshot": future_snap})

    resp = client.post("/api/v1/valuations/orchestrate", json=future_req.model_dump(mode="json"))
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is True
    assert data["reliability_status"] == "ABSTAIN"
    assert any("Look-ahead bias violation" in r for r in data["abstention_reasons"])


def test_extreme_negative_yield_raises_structured_valuation_error() -> None:
    import pytest
    from app.core.exceptions import ValuationComputationError
    from app.schemas.common import DiscountingMode
    from app.schemas.valuation import BondPricingRequest
    from app.valuation.deterministic import DeterministicPricingEngine

    base_req = _sample_request(instrument_id="NEG_DISC_BOND")
    annual_inst = base_req.instrument.model_copy(
        update={"frequency": CompoundingFrequency.ANNUAL}
    )
    pricing_req = BondPricingRequest(
        instrument=annual_inst,
        settlement_date=base_req.valuation_date,
        discount_mode=DiscountingMode.FLAT_YIELD,
        flat_yield=-0.05,
        spread_bps=0.0,
    ).model_copy(update={"spread_bps": -10000.0})
    with pytest.raises(ValuationComputationError):
        DeterministicPricingEngine().price(pricing_req)
