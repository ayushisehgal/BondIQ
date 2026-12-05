"""Profile BondIQ end-to-end orchestration latency, cache speedup, and batch throughput."""

from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas import (  # noqa: E402
    BatchValuationRequest,
    BondInstrument,
    CompoundingFrequency,
    CreditRating,
    DayCountConvention,
    LiquidityTier,
    MarketSnapshot,
    Seniority,
    ValuationPredictRequest,
)
from app.services.orchestrator import ValuationOrchestrator  # noqa: E402
from app.services.synthetic_market import build_synthetic_benchmark_curve  # noqa: E402


def _sample_request(idx: int = 1) -> ValuationPredictRequest:
    obs_date = date(2026, 6, 10)
    bond = BondInstrument(
        instrument_id=f"BENCH_ILLIQUID_{idx:03d}",
        issuer_id="ISS_0001",
        issuer_name="Sample Infra Finance Ltd",
        sector="Infrastructure",
        currency="INR",
        issue_date=date(2023, 6, 10),
        maturity_date=date(2029, 6, 10),
        face_value=Decimal("1000.00"),
        coupon_rate=0.088,
        frequency=CompoundingFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365,
        credit_rating=CreditRating.A_MINUS,
        seniority=Seniority.SENIOR_UNSECURED,
        liquidity_tier=LiquidityTier.ILLIQUID,
        outstanding_amount=Decimal("250000000"),
    )
    snapshot = MarketSnapshot(
        snapshot_id="SNAP_BENCH_2026_06_10",
        as_of_timestamp=datetime(2026, 6, 10, 10, 0, tzinfo=timezone.utc),
        benchmark_curve=build_synthetic_benchmark_curve("INR", obs_date),
        market_volatility_index=15.8,
    )
    return ValuationPredictRequest(
        instrument=bond,
        valuation_date=obs_date,
        market_snapshot=snapshot,
        trade_count_30d=2,
        days_since_last_trade=22,
        bid_ask_spread_bps=52.0,
        is_stale_observation=True,
    )


def main() -> None:
    orchestrator = ValuationOrchestrator()

    # 1. Cold execution (loads artifacts + candidate CSV into cache)
    t_cold_start = time.perf_counter()
    cold_report = orchestrator.execute(_sample_request(1))
    cold_ms = round((time.perf_counter() - t_cold_start) * 1000.0, 2)

    # 2. Warm execution (reuses cached models & candidate pool)
    t_warm_start = time.perf_counter()
    warm_report = orchestrator.execute(_sample_request(2))
    warm_ms = round((time.perf_counter() - t_warm_start) * 1000.0, 2)

    # 3. Batch execution (25 instruments)
    batch_req = BatchValuationRequest(items=[_sample_request(i) for i in range(1, 26)])
    batch_res = orchestrator.execute_batch(batch_req)

    # Save sample orchestrated valuation report
    sample_path = REPO_ROOT / "artifacts" / "sample_valuation_report.json"
    sample_path.write_text(
        json.dumps(warm_report.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )

    perf_summary = {
        "cold_single_ms": cold_ms,
        "warm_single_ms": warm_ms,
        "warm_step_timings_ms": warm_report.step_timings_ms,
        "batch_25_total_ms": batch_res.total_duration_ms,
        "batch_25_avg_per_bond_ms": round(batch_res.total_duration_ms / 25.0, 2),
        "sample_report_path": str(sample_path),
    }
    perf_path = REPO_ROOT / "artifacts" / "performance_benchmark.json"
    perf_path.write_text(json.dumps(perf_summary, indent=2), encoding="utf-8")
    print(json.dumps(perf_summary, indent=2))


if __name__ == "__main__":
    main()
