"""Comprehensive BondIQ component, scale (100/1k/10k), and concurrency benchmarks."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import QuantLib as ql
import scipy
import sklearn
import shap
import xgboost

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.explainability import explain_single_prediction  # noqa: E402
from app.ml.features import build_single_feature_row  # noqa: E402
from app.schemas import (  # noqa: E402
    BondInstrument,
    BondPricingRequest,
    ComparableSearchRequest,
    CompoundingFrequency,
    DayCountConvention,
    DiscountingMode,
    LiquidityTier,
    MarketSnapshot,
    Seniority,
    CreditRating,
    ValuationPredictRequest,
)
from app.services.orchestrator import ValuationOrchestrator  # noqa: E402
from app.services.synthetic_market import build_synthetic_benchmark_curve  # noqa: E402
from app.valuation.cashflows import BondCashFlowEngine  # noqa: E402
from app.valuation.comparables import ComparableBondEngine  # noqa: E402
from app.valuation.deterministic import DeterministicPricingEngine  # noqa: E402


def _summarize_latencies(latencies_ms: list[float], total_wall_s: float, peak_mb: float) -> dict[str, Any]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "total_wall_s": round(total_wall_s, 4),
        "throughput_per_sec": round(len(arr) / max(total_wall_s, 1e-9), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "peak_traced_memory_mb": round(peak_mb, 3),
    }


def _time_loop(n: int, fn: Callable[[int], Any]) -> dict[str, Any]:
    tracemalloc.start()
    latencies: list[float] = []
    t_all = time.perf_counter()
    for i in range(n):
        t0 = time.perf_counter()
        fn(i)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    total_s = time.perf_counter() - t_all
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return _summarize_latencies(latencies, total_s, peak / (1024.0 * 1024.0))


def main() -> None:
    obs_date = date(2026, 6, 10)
    curve = build_synthetic_benchmark_curve("INR", obs_date)
    cf_engine = BondCashFlowEngine()
    pricing_engine = DeterministicPricingEngine(cashflow_engine=cf_engine)
    comp_engine = ComparableBondEngine(pricing_engine=pricing_engine)
    orchestrator = ValuationOrchestrator(
        cashflow_engine=cf_engine,
        pricing_engine=pricing_engine,
        comparable_engine=comp_engine,
    )
    orchestrator.uncertainty_engine._ensure_loaded()
    candidates = comp_engine.load_default_candidates(as_of_date=obs_date)

    bonds = [
        BondInstrument(
            instrument_id=f"BENCH_B_{i:05d}",
            issuer_id="ISS_0001",
            issuer_name="Benchmark Issuer",
            sector="Infrastructure",
            currency="INR",
            issue_date=date(2023, 6, 10),
            maturity_date=date(2028 + (i % 6), 6, 10),
            face_value=Decimal("1000.00"),
            coupon_rate=round(0.075 + (i % 15) * 0.001, 4),
            frequency=CompoundingFrequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365,
            credit_rating=CreditRating.A_MINUS,
            seniority=Seniority.SENIOR_UNSECURED,
            liquidity_tier=LiquidityTier.ILLIQUID,
            outstanding_amount=Decimal("250000000"),
        )
        for i in range(100)
    ]

    snapshot = MarketSnapshot(
        snapshot_id="BENCH_SNAP",
        as_of_timestamp=datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc),
        benchmark_curve=curve,
        market_volatility_index=15.8,
    )

    sample_row_df = build_single_feature_row(
        coupon_rate=0.088,
        time_to_maturity_years=3.0,
        modified_duration=2.55,
        credit_rating="A-",
        benchmark_yield_pct=6.8,
        market_volatility_index=15.8,
        comparable_spread_bps=260.0,
        comparable_count=5,
        comparable_avg_distance=0.24,
        trade_count_30d=2,
        days_since_last_trade=22,
        bid_ask_spread_bps=52.0,
        outstanding_amount=2.5e8,
        is_stale_observation=True,
        sector="Infrastructure",
        seniority="SENIOR_UNSECURED",
        currency="INR",
        liquidity_tier="ILLIQUID",
        frequency="SEMI_ANNUAL",
    )

    # 1. Cash flow generation: 100, 1k, 10k
    cf_benchmarks = {
        "100": _time_loop(100, lambda i: cf_engine.build_schedule(bonds[i % 100], obs_date)),
        "1000": _time_loop(1000, lambda i: cf_engine.build_schedule(bonds[i % 100], obs_date)),
        "10000": _time_loop(10000, lambda i: cf_engine.build_schedule(bonds[i % 100], obs_date)),
    }

    # 2. Deterministic pricing: 100, 1k, 10k
    pricing_reqs = [
        BondPricingRequest(
            instrument=bonds[i],
            settlement_date=obs_date,
            discount_mode=DiscountingMode.YIELD_CURVE,
            yield_curve=curve,
            spread_bps=185.0,
        )
        for i in range(100)
    ]
    pricing_benchmarks = {
        "100": _time_loop(100, lambda i: pricing_engine.price(pricing_reqs[i % 100])),
        "1000": _time_loop(1000, lambda i: pricing_engine.price(pricing_reqs[i % 100])),
        "10000": _time_loop(10000, lambda i: pricing_engine.price(pricing_reqs[i % 100])),
    }

    # 3. Comparable retrieval (against 846-candidate pool): 100, 1k
    comp_reqs = [
        ComparableSearchRequest(
            instrument=bonds[i],
            valuation_date=obs_date,
            top_k=5,
            target_modified_duration=2.55,
            benchmark_curve=curve,
            candidates=candidates,
        )
        for i in range(100)
    ]
    comp_benchmarks = {
        "100": _time_loop(100, lambda i: comp_engine.search(comp_reqs[i % 100])),
        "1000": _time_loop(1000, lambda i: comp_engine.search(comp_reqs[i % 100])),
    }

    # 4. Single ML + cached SHAP inference (100 calls)
    assert orchestrator.spread_engine._total_pipe is not None
    single_ml_bench = _time_loop(
        100,
        lambda _: (
            orchestrator.spread_engine._total_pipe.predict(sample_row_df),  # type: ignore[union-attr]
            explain_single_prediction(
                orchestrator.spread_engine._total_pipe,  # type: ignore[arg-type]
                sample_row_df,
                background_trans=orchestrator.spread_engine._shap_background,
                explainer=orchestrator.spread_engine._shap_explainer,
            ),
        ),
    )

    # 5. Vectorized Batch ML + 12-Bootstrap inference (100, 1k, 10k rows)
    batch_ml_benchmarks: dict[str, Any] = {}
    for size in (100, 1000, 10000):
        batch_df = pd.concat([sample_row_df] * size, ignore_index=True)
        tracemalloc.start()
        t0 = time.perf_counter()
        _ = orchestrator.spread_engine._total_pipe.predict(batch_df)
        _ = [m.predict(batch_df) for m in orchestrator.uncertainty_engine._bootstrap_models]
        wall_s = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        batch_ml_benchmarks[str(size)] = {
            "batch_size": size,
            "total_wall_s": round(wall_s, 4),
            "throughput_bonds_per_sec": round(size / max(wall_s, 1e-9), 2),
            "avg_ms_per_bond": round((wall_s * 1000.0) / size, 4),
            "peak_traced_memory_mb": round(peak / (1024.0 * 1024.0), 3),
        }

    # 6. Uncertainty calculation (single-bond assess_uncertainty x 100)
    val_reqs = [
        ValuationPredictRequest(
            instrument=bonds[i],
            valuation_date=obs_date,
            market_snapshot=snapshot,
            trade_count_30d=2,
            days_since_last_trade=22,
            bid_ask_spread_bps=52.0,
            is_stale_observation=True,
            candidates=candidates,
        )
        for i in range(100)
    ]
    uncertainty_bench = _time_loop(
        100, lambda i: orchestrator.uncertainty_engine.assess_uncertainty(val_reqs[i % 100])
    )

    # 7. Full 14-step workflow: 100 sequential + 100 concurrent
    full_seq_bench = _time_loop(100, lambda i: orchestrator.execute(val_reqs[i % 100]))

    tracemalloc.start()
    t_conc = time.perf_counter()
    conc_latencies: list[float] = []

    def _run_one(req: ValuationPredictRequest) -> float:
        ts = time.perf_counter()
        orchestrator.execute(req)
        return (time.perf_counter() - ts) * 1000.0

    with ThreadPoolExecutor(max_workers=12) as pool:
        conc_latencies = list(pool.map(_run_one, val_reqs))
    conc_wall_s = time.perf_counter() - t_conc
    _, conc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    full_conc_bench = _summarize_latencies(
        conc_latencies, conc_wall_s, conc_peak / (1024.0 * 1024.0)
    )

    report = {
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_logical_cores": os.cpu_count(),
            "quantlib_version": ql.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scipy_version": scipy.__version__,
            "scikit_learn_version": sklearn.__version__,
            "xgboost_version": xgboost.__version__,
            "shap_version": shap.__version__,
        },
        "benchmarks": {
            "cashflow_generation": cf_benchmarks,
            "deterministic_pricing": pricing_benchmarks,
            "comparable_retrieval": comp_benchmarks,
            "single_ml_plus_cached_shap": single_ml_bench,
            "vectorized_batch_ml_plus_bootstrap": batch_ml_benchmarks,
            "uncertainty_assessment": uncertainty_bench,
            "full_orchestrated_sequential_100": full_seq_bench,
            "full_orchestrated_concurrent_100_12workers": full_conc_bench,
        },
    }

    out_path = REPO_ROOT / "artifacts" / "scale_benchmark_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
