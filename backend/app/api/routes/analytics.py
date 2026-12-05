"""Real backend analytics, calibration summary, and market curve telemetry endpoints."""

from __future__ import annotations

import json
import threading
from collections import deque
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.base import ValuationRunRecord
from app.database.session import get_optional_db
from app.ml.features import (
    create_chronological_issuer_splits,
    enrich_splits_with_point_in_time_comparables,
    prepare_feature_frame,
)
from app.ml.spread_model import SpreadPredictionEngine
from app.schemas.valuation import OrchestratedValuationReport
from app.services.synthetic_market import build_synthetic_benchmark_curve

router = APIRouter(prefix="/analytics", tags=["analytics"])

_SESSION_LOCK = threading.Lock()
_SESSION_VALUATIONS: deque[dict[str, Any]] = deque(maxlen=200)


def record_session_valuation(report: OrchestratedValuationReport) -> None:
    """Record a completed valuation summary in memory for stateless session dashboards."""
    width_90: float | None = None
    for interval in report.prediction_intervals:
        if abs(interval.nominal_coverage - 0.90) < 1e-6:
            width_90 = round(interval.upper_spread_bps - interval.lower_spread_bps, 4)
            break

    entry = {
        "valuation_id": report.valuation_id,
        "instrument_id": report.instrument.instrument_id,
        "issuer_name": report.instrument.issuer_name,
        "valuation_date": report.valuation_date.isoformat(),
        "valuation_timestamp": report.valuation_timestamp.isoformat(),
        "market_data_timestamp": report.market_data_timestamp.isoformat(),
        "abstained": report.abstained,
        "reliability_status": report.reliability_status,
        "clean_price": float(report.clean_price) if report.clean_price is not None else None,
        "point_spread_bps": report.point_spread_bps,
        "interval_width_90_bps": width_90,
    }
    with _SESSION_LOCK:
        _SESSION_VALUATIONS.appendleft(entry)


def _resolve_repo_path(relative_path: str) -> Path:
    candidate = Path(relative_path)
    if candidate.exists():
        return candidate
    return Path(__file__).resolve().parents[4] / relative_path


@lru_cache(maxsize=1)
def _load_static_model_and_market_analytics() -> dict[str, Any]:
    """Load real calibration diagnostics, SHAP importance, spread distribution, and test scatter."""
    settings = get_settings()
    model_dir = _resolve_repo_path(str(settings.model_registry_dir / "bondiq-spread-v1.0.0"))
    unc_dir = _resolve_repo_path("artifacts/uncertainty")
    market_csv = _resolve_repo_path("data/synthetic/synthetic_bonds_market.csv")
    truth_csv = _resolve_repo_path("data/synthetic/synthetic_bonds_ground_truth.csv")

    ml_meta: dict[str, Any] = {}
    if (model_dir / "metadata.json").exists():
        ml_meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))

    cal_diag: dict[str, Any] = {}
    if (unc_dir / "calibration_diagnostics.json").exists():
        cal_diag = json.loads((unc_dir / "calibration_diagnostics.json").read_text(encoding="utf-8"))

    # Credit spread distribution + actual vs predicted test sample (real model predictions on holdout)
    spread_histogram: list[dict[str, Any]] = []
    actual_vs_predicted: list[dict[str, Any]] = []
    latest_synthetic_date: str | None = None

    if market_csv.exists() and truth_csv.exists():
        mkt_df = pd.read_csv(market_csv)
        truth_df = pd.read_csv(truth_csv)
        latest_synthetic_date = str(mkt_df["observation_date"].max())

        spreads = truth_df["true_credit_spread_bps"].to_numpy(dtype=np.float64)
        bins = [0, 75, 150, 225, 300, 450, 650, 1000, 2000]
        labels = ["0-75", "75-150", "150-225", "225-300", "300-450", "450-650", "650-1000", "1000+"]
        counts, _ = np.histogram(spreads, bins=bins)
        spread_histogram = [
            {"bucket_bps": lbl, "count": int(cnt)} for lbl, cnt in zip(labels, counts)
        ]

        # Real out-of-sample test predictions from serialized model (strict split-first isolation)
        spread_engine = SpreadPredictionEngine()
        try:
            spread_engine.ensure_loaded()
            merged = mkt_df.merge(
                truth_df,
                on=["observation_id", "instrument_id", "observation_date"],
                how="inner",
            )
            raw_splits = create_chronological_issuer_splits(merged, seed=42)
            splits = enrich_splits_with_point_in_time_comparables(raw_splits)
            test_df = splits.test_seen_df.iloc[::18].head(90).copy()
            x_test = prepare_feature_frame(test_df)
            preds, _, _, _ = spread_engine.predict_spread_components(x_test)
            q90 = float(cal_diag.get("conformal_quantiles_bps", {}).get("90%", 41.96))

            for row, pred_s in zip(test_df.to_dict(orient="records"), preds):
                actual_s = float(row["true_total_spread_bps"])
                low_s = max(0.0, float(pred_s) - q90)
                high_s = float(pred_s) + q90
                actual_vs_predicted.append(
                    {
                        "instrument_id": str(row["instrument_id"]),
                        "credit_rating": str(row["credit_rating"]),
                        "liquidity_tier": str(row["liquidity_tier"]),
                        "actual_spread_bps": round(actual_s, 2),
                        "predicted_spread_bps": round(float(pred_s), 2),
                        "lower_90_bps": round(low_s, 2),
                        "upper_90_bps": round(high_s, 2),
                        "covered_90": bool(low_s <= actual_s <= high_s),
                    }
                )
        except Exception:
            actual_vs_predicted = []

    as_of = date.fromisoformat(latest_synthetic_date) if latest_synthetic_date else date(2026, 6, 10)
    curves = {
        ccy: [
            {"tenor_years": pt.tenor_years, "rate_pct": round(pt.rate * 100.0, 4)}
            for pt in build_synthetic_benchmark_curve(ccy, as_of).points
        ]
        for ccy in ("INR", "USD", "EUR")
    }

    return {
        "model_version": ml_meta.get("model_version"),
        "feature_schema_version": ml_meta.get("feature_schema_version"),
        "selected_algorithms": ml_meta.get("selected_algorithms", {}),
        "global_shap_importance": ml_meta.get("global_shap_importance_total_spread", []),
        "shap_causality_disclaimer": ml_meta.get("shap_causality_disclaimer"),
        "calibration_diagnostics": cal_diag,
        "credit_spread_distribution": spread_histogram,
        "actual_vs_predicted_sample": actual_vs_predicted,
        "yield_curves": curves,
        "yield_curve_as_of_date": as_of.isoformat(),
    }


@router.get("/dashboard", summary="Real backend analytics for BondIQ dashboard views")
def get_dashboard_analytics(
    db: Session | None = Depends(get_optional_db),
) -> dict[str, Any]:
    """Return live valuation KPIs (from DB/session) plus real calibration, SHAP, and market data."""
    static_data = _load_static_model_and_market_analytics()

    live_runs: list[dict[str, Any]] = []
    source_mode = "session_memory"
    if db is not None:
        source_mode = "postgresql_db"
        rows = (
            db.execute(
                select(ValuationRunRecord)
                .order_by(ValuationRunRecord.created_at.desc())
                .limit(200)
            )
            .scalars()
            .all()
        )
        for r in rows:
            width_90 = None
            for iv in r.intervals_json:
                if abs(float(iv.get("nominal_coverage", 0.0)) - 0.90) < 1e-6:
                    width_90 = round(
                        float(iv["upper_spread_bps"]) - float(iv["lower_spread_bps"]), 4
                    )
                    break
            live_runs.append(
                {
                    "valuation_id": r.valuation_id,
                    "instrument_id": r.instrument_id,
                    "issuer_name": r.instrument_id,
                    "valuation_date": r.valuation_date,
                    "valuation_timestamp": r.valuation_timestamp.isoformat(),
                    "market_data_timestamp": r.market_timestamp.isoformat(),
                    "abstained": r.abstained,
                    "reliability_status": r.reliability_status,
                    "clean_price": r.fair_clean_price,
                    "point_spread_bps": r.total_spread_bps,
                    "interval_width_90_bps": width_90,
                }
            )
    else:
        with _SESSION_LOCK:
            live_runs = list(_SESSION_VALUATIONS)

    has_live_runs = len(live_runs) > 0
    if has_live_runs:
        total_eval = len(live_runs)
        successful = sum(1 for r in live_runs if not r["abstained"])
        low_rel = sum(1 for r in live_runs if r["reliability_status"] == "LOW")
        abstained = sum(1 for r in live_runs if r["abstained"])
        widths = [r["interval_width_90_bps"] for r in live_runs if r["interval_width_90_bps"] is not None]
        avg_width = round(float(np.mean(widths)), 2) if widths else 0.0
        latest_mkt_ts = live_runs[0]["market_data_timestamp"]

        rel_counts = {
            status: sum(1 for r in live_runs if r["reliability_status"] == status)
            for status in ("HIGH", "MEDIUM", "LOW", "ABSTAIN")
        }
        trends = [
            {
                "label": r["instrument_id"],
                "timestamp": r["valuation_timestamp"],
                "clean_price": r["clean_price"],
                "spread_bps": r["point_spread_bps"],
                "reliability_status": r["reliability_status"],
            }
            for r in reversed(live_runs[:20])
        ]
    else:
        # Demo baseline computed strictly from real out-of-sample test evaluation records (explicitly tagged is_demo_data=True)
        sample_pts = static_data.get("actual_vs_predicted_sample", [])
        cal_regimes = static_data.get("calibration_diagnostics", {}).get("regimes", {})
        future_90 = cal_regimes.get("future_time_seen_issuers", {}).get("levels", {}).get("90%", {})

        total_eval = len(sample_pts)
        successful = total_eval
        low_rel = sum(
            1
            for pt in sample_pts
            if pt.get("liquidity_tier") in ("ILLIQUID", "HIGHLY_ILLIQUID")
        )
        abstained = 0
        avg_width = round(float(future_90.get("avg_interval_width_bps", 0.0)), 2)
        latest_mkt_ts = f"{static_data['yield_curve_as_of_date']}T00:00:00Z"

        high_cnt = sum(1 for pt in sample_pts if pt.get("liquidity_tier") == "LIQUID")
        med_cnt = sum(1 for pt in sample_pts if pt.get("liquidity_tier") == "SEMI_LIQUID")
        rel_counts = {
            "HIGH": high_cnt,
            "MEDIUM": med_cnt,
            "LOW": low_rel,
            "ABSTAIN": 0,
        }
        trends = [
            {
                "label": pt["instrument_id"],
                "timestamp": static_data["yield_curve_as_of_date"],
                "clean_price": None,
                "spread_bps": pt["predicted_spread_bps"],
                "reliability_status": (
                    "LOW"
                    if pt["liquidity_tier"] in ("ILLIQUID", "HIGHLY_ILLIQUID")
                    else ("MEDIUM" if pt["liquidity_tier"] == "SEMI_LIQUID" else "HIGH")
                ),
            }
            for pt in sample_pts[:18]
        ]

    return {
        "is_demo_data": not has_live_runs,
        "telemetry_source": source_mode if has_live_runs else "synthetic_demo_baseline",
        "kpis": {
            "total_bonds_evaluated": total_eval,
            "successful_valuations": successful,
            "low_reliability_valuations": low_rel,
            "abstained_valuations": abstained,
            "avg_interval_width_90_bps": avg_width,
            "latest_market_data_timestamp": latest_mkt_ts,
        },
        "valuation_trends": trends,
        "reliability_distribution": [
            {"status": k, "count": v} for k, v in rel_counts.items()
        ],
        "recent_runs": live_runs[:15],
        **static_data,
    }
