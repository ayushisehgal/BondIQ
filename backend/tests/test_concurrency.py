"""Concurrency stress tests: 100 parallel valuations, shared DB consistency, and zero state corruption."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.database.base import Base, ValuationRunRecord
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
from app.services.orchestrator import ValuationOrchestrator


def _build_request(idx: int, *, identical_instrument: bool = False) -> ValuationPredictRequest:
    inst_id = "CONC_IDENTICAL" if identical_instrument else f"CONC_BOND_{idx:03d}"
    bond = BondInstrument(
        instrument_id=inst_id,
        issuer_id="ISS_0001",
        issuer_name="Concurrency Test Infra",
        sector="Infrastructure",
        currency="INR",
        issue_date=date(2023, 6, 10),
        maturity_date=date(2029, 6, 10),
        face_value=Decimal("1000.00"),
        coupon_rate=0.088 if identical_instrument else round(0.075 + (idx % 10) * 0.002, 4),
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365,
        credit_rating=CreditRating.A_MINUS,
        seniority=Seniority.SENIOR_UNSECURED,
        liquidity_tier=LiquidityTier.ILLIQUID,
        outstanding_amount=Decimal("250000000"),
    )
    curve = YieldCurve(
        curve_id="IN_CONC_CURVE",
        version="1.0.0",
        currency="INR",
        as_of_date=date(2026, 6, 10),
        points=[
            YieldCurvePoint(tenor_years=0.25, rate=0.064),
            YieldCurvePoint(tenor_years=5.0, rate=0.069),
            YieldCurvePoint(tenor_years=15.0, rate=0.072),
        ],
    )
    snapshot = MarketSnapshot(
        snapshot_id="CONC_SNAP",
        as_of_timestamp=datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc),
        benchmark_curve=curve,
        market_volatility_index=15.5,
    )
    peers = [
        ComparableCandidate(
            instrument_id="CONC_PEER_1",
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
        candidates=peers,
    )


def test_100_concurrent_identical_requests_are_race_free_and_bitwise_consistent() -> None:
    """100 concurrent threads hitting a cold orchestrator yield identical valuation results."""
    orchestrator = ValuationOrchestrator()
    requests = [_build_request(i, identical_instrument=True) for i in range(100)]

    with ThreadPoolExecutor(max_workers=12) as pool:
        reports = list(pool.map(orchestrator.execute, requests))

    assert len(reports) == 100
    valuation_ids = {r.valuation_id for r in reports}
    assert len(valuation_ids) == 100

    ref = reports[0]
    for r in reports[1:]:
        assert r.clean_price == ref.clean_price
        assert r.dirty_price == ref.dirty_price
        assert r.point_spread_bps == ref.point_spread_bps
        assert r.bootstrap_uncertainty == ref.bootstrap_uncertainty
        assert r.prediction_intervals == ref.prediction_intervals


def test_concurrent_database_persistence_for_same_bond_and_curve(tmp_path: Path) -> None:
    """Concurrent DB transactions for the same bond/curve never fail on unique constraints."""
    db_path = tmp_path / "conc_audit.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    with engine.connect() as conn:
        conn.exec_driver_sql("PRAGMA journal_mode=WAL")
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    orchestrator = ValuationOrchestrator()
    orchestrator.uncertainty_engine._ensure_loaded()

    def _worker(idx: int) -> str:
        req = _build_request(idx, identical_instrument=(idx % 2 == 0))
        with session_factory() as db:
            rep = orchestrator.execute(req, db=db)
            assert rep.persisted is True
            return rep.valuation_id

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            val_ids = list(pool.map(_worker, range(32)))

        assert len(set(val_ids)) == 32
        with session_factory() as db:
            count = db.execute(select(func.count()).select_from(ValuationRunRecord)).scalar_one()
            assert count == 32
    finally:
        engine.dispose()
