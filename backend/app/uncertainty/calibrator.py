"""Module 6: Bootstrap Epistemic Uncertainty & Split Conformal Calibration Engine."""

from __future__ import annotations

import json
import math
import platform
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from app.core.config import get_settings
from app.core.exceptions import (
    CurveExtrapolationError,
    InvalidInstrumentError,
    ModelNotTrainedError,
)
from app.ml.explainability import CAUSALITY_DISCLAIMER
from app.ml.features import (
    ALL_FEATURE_COLUMNS,
    build_preprocessor,
    build_single_feature_row,
    create_chronological_issuer_splits,
    enrich_splits_with_point_in_time_comparables,
    prepare_feature_frame,
)
from app.ml.spread_model import SpreadPredictionEngine
from app.monitoring.drift import (
    ModelMonitoringEngine,
    OODReferenceProfile,
    fit_ood_profile,
)
from app.monitoring.risk_validation import RiskValidationEngine
from app.schemas.common import AuditMetadata, CouponType, CreditRating, DiscountingMode
from app.schemas.valuation import (
    BondPricingRequest,
    BootstrapUncertaintyDiagnostics,
    CalibratedIntervalLevel,
    ComparableSearchRequest,
    DeterministicValuationResult,
    FullValuationReportResponse,
    OODAssessment,
    ValuationPredictRequest,
    ValuationUncertaintyResponse,
)
from app.services.market_data import YieldCurveModel
from app.services.synthetic_market import RATING_NOTCH_MAP
from app.valuation.comparables import ComparableBondEngine
from app.valuation.deterministic import DeterministicPricingEngine

MIN_CALIBRATION_STRATUM_SAMPLES = 30

EXCHANGEABILITY_CAVEAT = (
    "Group-conditional split-conformal coverage guarantees (P(Y in C(X) | X in G) >= 1 - alpha) "
    "depend on within-stratum exchangeability between the calibration sample and future test "
    "observations. Under financial regime shifts, market stress, or unseen issuer distributions, "
    "empirical coverage may deviate from nominal levels; undersampled strata (n < 30) conservatively "
    "fall back to parent envelopes and downgrade reliability to LOW."
)


def build_conformal_calibration_state(
    cal_df: pd.DataFrame,
    abs_residuals: np.ndarray,
    *,
    min_stratum_samples: int = MIN_CALIBRATION_STRATUM_SAMPLES,
) -> dict[str, Any]:
    """Build sorted residual pools globally and across (rating_bucket, liquidity_tier) strata."""
    clean_res = np.asarray(abs_residuals, dtype=np.float64)
    global_sorted = np.sort(clean_res, kind="mergesort")

    rating_buckets = cal_df["credit_rating"].astype(str).map(_rating_bucket).to_numpy()
    liq_tiers = cal_df["liquidity_tier"].astype(str).to_numpy()

    by_rating: dict[str, np.ndarray] = {}
    for rb in sorted(set(rating_buckets)):
        mask = rating_buckets == rb
        by_rating[str(rb)] = np.sort(clean_res[mask], kind="mergesort")

    by_liq: dict[str, np.ndarray] = {}
    for lt in sorted(set(liq_tiers)):
        mask = liq_tiers == lt
        by_liq[str(lt)] = np.sort(clean_res[mask], kind="mergesort")

    by_joint: dict[str, np.ndarray] = {}
    for rb in sorted(set(rating_buckets)):
        for lt in sorted(set(liq_tiers)):
            mask = (rating_buckets == rb) & (liq_tiers == lt)
            if int(np.sum(mask)) > 0:
                by_joint[f"{rb}|{lt}"] = np.sort(clean_res[mask], kind="mergesort")

    return {
        "method": "hierarchical_mondrian_rating_liquidity",
        "min_stratum_samples": int(min_stratum_samples),
        "global": global_sorted,
        "by_rating_bucket": by_rating,
        "by_liquidity_tier": by_liq,
        "by_rating_liquidity": by_joint,
    }


def resolve_group_conformal_quantile(
    cal_state: dict[str, Any] | np.ndarray,
    *,
    credit_rating: str,
    liquidity_tier: str,
    nominal_coverage: float,
) -> tuple[float, int, str, bool, str | None]:
    """
    Resolve finite-sample split-conformal quantile for (credit_rating, liquidity_tier).

    Returns (quantile_bps, stratum_sample_size, stratum_label, sample_sufficient, warning).
    If joint stratum has >= min_stratum_samples, uses exact Mondrian stratum quantile.
    If joint stratum is undersampled (< min_stratum_samples), conservatively uses the
    maximum quantile across sufficiently sampled parent strata (rating_bucket, liquidity_tier,
    global), marks sample_sufficient=False, and emits an explicit warning.
    """
    if not isinstance(cal_state, dict):
        arr = np.asarray(cal_state, dtype=np.float64)
        q = finite_sample_conformal_quantile(arr, nominal_coverage)
        return q, int(len(arr)), "global", True, None

    min_n = int(cal_state.get("min_stratum_samples", MIN_CALIBRATION_STRATUM_SAMPLES))
    rb = _rating_bucket(str(credit_rating))
    lt = str(liquidity_tier)
    joint_key = f"{rb}|{lt}"

    joint_arr = cal_state.get("by_rating_liquidity", {}).get(joint_key)
    joint_n = int(len(joint_arr)) if joint_arr is not None else 0
    if joint_arr is not None and joint_n >= min_n:
        q_val = finite_sample_conformal_quantile(joint_arr, nominal_coverage)
        return q_val, joint_n, f"mondrian:{joint_key}", True, None

    # Undersampled or unseen joint stratum: choose conservative maximum over sufficient parent strata
    candidates: list[tuple[float, int, str]] = []
    rb_arr = cal_state.get("by_rating_bucket", {}).get(rb)
    if rb_arr is not None and len(rb_arr) >= min_n:
        candidates.append(
            (finite_sample_conformal_quantile(rb_arr, nominal_coverage), int(len(rb_arr)), f"rating:{rb}")
        )
    lt_arr = cal_state.get("by_liquidity_tier", {}).get(lt)
    if lt_arr is not None and len(lt_arr) >= min_n:
        candidates.append(
            (finite_sample_conformal_quantile(lt_arr, nominal_coverage), int(len(lt_arr)), f"liquidity:{lt}")
        )
    global_arr = cal_state["global"]
    candidates.append(
        (finite_sample_conformal_quantile(global_arr, nominal_coverage), int(len(global_arr)), "global")
    )

    best_q, best_n, best_label = max(candidates, key=lambda item: item[0])
    warn = (
        f"Calibration stratum '{joint_key}' has {joint_n} < {min_n} calibration samples; "
        f"using conservative envelope '{best_label}' (n={best_n}) and downgrading reliability to LOW."
    )
    return best_q, best_n, f"fallback:{best_label}", False, warn


def finite_sample_conformal_quantile(
    abs_residuals: np.ndarray,
    nominal_coverage: float,
) -> float:
    """
    Compute exact finite-sample split-conformal quantile:
    k = ceil((n_cal + 1) * nominal_coverage), returning the k-th order statistic R_(k).
    """
    if not (0.0 < nominal_coverage < 1.0):
        raise ValueError(f"nominal_coverage must lie in (0, 1); got {nominal_coverage}")

    clean = np.asarray(abs_residuals, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    n_cal = len(clean)
    if n_cal == 0:
        raise ValueError("Calibration residuals cannot be empty.")

    sorted_res = np.sort(clean, kind="mergesort")
    k = math.ceil((n_cal + 1) * nominal_coverage)
    if k > n_cal:
        # Finite-sample rank exceeds available calibration samples; return max with caution
        return float(sorted_res[-1])
    idx = max(0, k - 1)
    return float(sorted_res[idx])


def compute_winkler_interval_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> float:
    """Compute mean Winkler interval score (lower is better; penalizes width and miscoverage)."""
    width = upper - lower
    below = np.maximum(0.0, lower - y_true)
    above = np.maximum(0.0, y_true - upper)
    scores = width + (2.0 / alpha) * (below + above)
    return float(np.mean(scores))


def _maturity_bucket(ttm: float) -> str:
    if ttm < 3.0:
        return "<3Y"
    if ttm <= 7.0:
        return "3Y-7Y"
    return "7Y+"


def _rating_bucket(rating: str) -> str:
    try:
        notch = RATING_NOTCH_MAP.get(CreditRating(rating))
    except ValueError:
        return "OTHER"
    if notch is None:
        return "OTHER"
    if notch <= 4:
        return "AAA/AA"
    if notch <= 7:
        return "A"
    if notch <= 10:
        return "BBB"
    return "HY(BB_and_below)"


def evaluate_coverage_diagnostics(
    *,
    eval_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sorted_cal_residuals: dict[str, Any] | np.ndarray,
    nominal_levels: tuple[float, ...] = (0.80, 0.90, 0.95),
) -> dict[str, Any]:
    """Evaluate empirical coverage, adaptive width, coverage error, MAE, Winkler score, and strata."""
    mae_bps = round(float(np.mean(np.abs(y_true - y_pred))), 4)
    level_results: dict[str, Any] = {}

    ratings = eval_df["credit_rating"].astype(str).tolist()
    liq_tiers = eval_df["liquidity_tier"].astype(str).tolist()

    for cov in nominal_levels:
        if isinstance(sorted_cal_residuals, dict):
            # Cache resolved quantiles per unique (rating_bucket, liquidity_tier) pair
            pair_cache: dict[tuple[str, str], tuple[float, bool]] = {}
            q_vec = np.empty(len(ratings), dtype=np.float64)
            suff_vec = np.empty(len(ratings), dtype=bool)
            for idx, (r_str, l_str) in enumerate(zip(ratings, liq_tiers)):
                rb = _rating_bucket(r_str)
                key = (rb, l_str)
                if key not in pair_cache:
                    q_v, _, _, suff_v, _ = resolve_group_conformal_quantile(
                        sorted_cal_residuals,
                        credit_rating=r_str,
                        liquidity_tier=l_str,
                        nominal_coverage=cov,
                    )
                    pair_cache[key] = (q_v, suff_v)
                q_vec[idx], suff_vec[idx] = pair_cache[key]
            rep_q = float(np.mean(q_vec))
        else:
            q_scalar = finite_sample_conformal_quantile(sorted_cal_residuals, cov)
            q_vec = np.full(len(y_pred), q_scalar, dtype=np.float64)
            suff_vec = np.ones(len(y_pred), dtype=bool)
            rep_q = q_scalar

        lower = np.maximum(0.0, y_pred - q_vec)
        upper = y_pred + q_vec
        covered = (y_true >= lower) & (y_true <= upper)
        emp_cov = float(np.mean(covered))
        avg_width = float(np.mean(upper - lower))
        interval_score = compute_winkler_interval_score(y_true, lower, upper, alpha=1.0 - cov)

        strata_df = pd.DataFrame(
            {
                "covered": covered.astype(float),
                "width": upper - lower,
                "sufficient": suff_vec.astype(float),
                "rating_bucket": eval_df["credit_rating"].astype(str).map(_rating_bucket),
                "maturity_bucket": eval_df["time_to_maturity_years"].astype(float).map(_maturity_bucket),
                "liquidity_tier": eval_df["liquidity_tier"].astype(str),
            }
        )
        stratified: dict[str, dict[str, dict[str, float | int]]] = {}
        for col in ("rating_bucket", "maturity_bucket", "liquidity_tier"):
            col_map: dict[str, dict[str, float | int]] = {}
            for name, grp in strata_df.groupby(col, sort=True):
                col_map[str(name)] = {
                    "count": int(len(grp)),
                    "empirical_coverage": round(float(grp["covered"].mean()), 4),
                    "coverage_error": round(float(grp["covered"].mean()) - cov, 4),
                    "avg_width_bps": round(float(grp["width"].mean()), 4),
                    "sufficient_fraction": round(float(grp["sufficient"].mean()), 4),
                }
            stratified[col] = col_map

        level_results[f"{int(round(cov * 100))}%"] = {
            "nominal_coverage": cov,
            "conformal_quantile_bps": round(rep_q, 4),
            "empirical_coverage": round(emp_cov, 4),
            "coverage_error": round(emp_cov - cov, 4),
            "avg_interval_width_bps": round(avg_width, 4),
            "interval_score": round(interval_score, 4),
            "stratified": stratified,
        }

    return {
        "sample_count": int(len(y_true)),
        "mae_bps": mae_bps,
        "levels": level_results,
    }


@dataclass(frozen=True, slots=True)
class UncertaintyTrainingResult:
    """Artifacts and diagnostics produced by training bootstrap + conformal calibration."""

    calibration_version: str
    uncertainty_dir: Path
    diagnostics: dict[str, Any]


class UncertaintyCalibratorTrainer:
    """Trains bootstrap epistemic ensembles and split-conformal calibration without test leakage."""

    CALIBRATION_VERSION = "1.0.0"

    def __init__(self, *, n_bootstraps: int = 12, seed: int = 42) -> None:
        self.n_bootstraps = n_bootstraps
        self.seed = seed

    def train_and_calibrate(
        self,
        *,
        market_csv_path: Path,
        ground_truth_csv_path: Path,
        model_dir: Path,
        calibration_window_dates: int = 2,
    ) -> UncertaintyTrainingResult:
        """
        Fit bootstrap estimators on training data only, calibrate split-conformal quantiles
        exclusively on validation/calibration dates (never touching test data), and evaluate
        IID, future-date, unseen-issuer, and stress-regime coverage.
        """
        spread_engine = SpreadPredictionEngine(model_dir=model_dir)
        spread_engine.ensure_loaded()

        market_df = pd.read_csv(market_csv_path)
        truth_df = pd.read_csv(ground_truth_csv_path)
        merged_base = market_df.merge(
            truth_df,
            on=["observation_id", "instrument_id", "observation_date"],
            how="inner",
            validate="one_to_one",
        )
        raw_splits = create_chronological_issuer_splits(merged_base, seed=self.seed)
        splits = enrich_splits_with_point_in_time_comparables(raw_splits)

        # Calibration window: strictly uses latest `calibration_window_dates` from non-test validation dates
        val_dates_sorted = sorted(splits.val_df["observation_date"].astype(str).unique().tolist())
        cal_dates = set(val_dates_sorted[-min(calibration_window_dates, len(val_dates_sorted)) :])
        cal_df = splits.val_df[splits.val_df["observation_date"].astype(str).isin(cal_dates)].copy()

        # Verify ZERO overlap with any test set
        test_obs_ids = set(splits.test_seen_df["observation_id"]).union(
            set(splits.test_unseen_issuer_df["observation_id"])
        )
        assert set(cal_df["observation_id"]).isdisjoint(test_obs_ids)
        assert set(splits.train_df["observation_id"]).isdisjoint(set(cal_df["observation_id"]))

        x_train = prepare_feature_frame(splits.train_df)
        y_train = splits.train_df["true_total_spread_bps"].to_numpy(dtype=np.float64)

        x_cal = prepare_feature_frame(cal_df)
        y_cal = cal_df["true_total_spread_bps"].to_numpy(dtype=np.float64)

        # 1. Fit Bootstrap Ensemble exclusively on train_df
        rng = np.random.default_rng(self.seed)
        bootstrap_models: list[Pipeline] = []
        n_train = len(x_train)
        for b in range(self.n_bootstraps):
            boot_idx = rng.integers(0, n_train, size=n_train)
            xb = x_train.iloc[boot_idx]
            yb = y_train[boot_idx]
            boot_pipe = Pipeline(
                steps=[
                    ("prep", build_preprocessor(scale_numeric=False)),
                    (
                        "model",
                        XGBRegressor(
                            n_estimators=160,
                            learning_rate=0.06,
                            max_depth=5,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            random_state=self.seed + b + 1,
                            n_jobs=4,
                        ),
                    ),
                ]
            )
            boot_pipe.fit(xb, yb)
            bootstrap_models.append(boot_pipe)

        # 2. Split Conformal Residuals on held-out calibration dataset (using deployed additive estimator)
        cal_preds, _, _, _ = spread_engine.predict_spread_components(x_cal)
        raw_cal_residuals = np.abs(y_cal - cal_preds)
        cal_state = build_conformal_calibration_state(cal_df, raw_cal_residuals)
        cal_residuals = cal_state["global"]

        # 3. Fit OOD reference profile on training features & issuers
        ood_profile = fit_ood_profile(x_train, splits.train_df)

        # 4. Evaluate across 4 distinct regimes:
        #    (a) IID holdout within training period (clean sub-experiment)
        #    (b) Future time periods (seen issuers)
        #    (c) Unseen issuers (future time periods)
        #    (d) Simulated market stress periods
        iid_diag = self._evaluate_iid_split(splits.train_df, seed=self.seed)

        x_future = prepare_feature_frame(splits.test_seen_df)
        y_future = splits.test_seen_df["true_total_spread_bps"].to_numpy(dtype=np.float64)
        p_future, _, _, _ = spread_engine.predict_spread_components(x_future)
        future_diag = evaluate_coverage_diagnostics(
            eval_df=splits.test_seen_df,
            y_true=y_future,
            y_pred=p_future,
            sorted_cal_residuals=cal_state,
        )

        x_unseen = prepare_feature_frame(splits.test_unseen_issuer_df)
        y_unseen = splits.test_unseen_issuer_df["true_total_spread_bps"].to_numpy(dtype=np.float64)
        p_unseen, _, _, _ = spread_engine.predict_spread_components(x_unseen)
        unseen_diag = evaluate_coverage_diagnostics(
            eval_df=splits.test_unseen_issuer_df,
            y_true=y_unseen,
            y_pred=p_unseen,
            sorted_cal_residuals=cal_state,
        )

        # Simulated stress regime: test observations under STRESS credit regime or elevated VIX
        test_combined = pd.concat([splits.test_seen_df, splits.test_unseen_issuer_df], ignore_index=True)
        stress_mask = (test_combined["credit_regime"] == "STRESS") | (
            test_combined["market_volatility_index"] >= 20.0
        )
        stress_df = test_combined[stress_mask].copy()
        if len(stress_df) < 50:
            # Fallback to top-20% highest volatility / liquidity shock rows in test_combined
            vol_thr = float(test_combined["market_volatility_index"].quantile(0.80))
            stress_df = test_combined[test_combined["market_volatility_index"] >= vol_thr].copy()

        x_stress = prepare_feature_frame(stress_df)
        y_stress = stress_df["true_total_spread_bps"].to_numpy(dtype=np.float64)
        p_stress, _, _, _ = spread_engine.predict_spread_components(x_stress)
        stress_diag = evaluate_coverage_diagnostics(
            eval_df=stress_df,
            y_true=y_stress,
            y_pred=p_stress,
            sorted_cal_residuals=cal_state,
        )

        uncertainty_dir = model_dir / "uncertainty"
        uncertainty_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bootstrap_models, uncertainty_dir / "bootstrap_ensemble.joblib")
        joblib.dump(cal_state, uncertainty_dir / "conformal_residuals.joblib")
        joblib.dump(ood_profile, uncertainty_dir / "ood_profile.joblib")

        conformal_quantiles = {
            f"{int(round(c * 100))}%": round(
                finite_sample_conformal_quantile(cal_residuals, c), 4
            )
            for c in (0.80, 0.90, 0.95)
        }
        stratum_quantiles_90 = {
            "rating_bucket": {
                k: {
                    "count": int(len(arr)),
                    "sufficient": bool(len(arr) >= MIN_CALIBRATION_STRATUM_SAMPLES),
                    "q90_bps": round(finite_sample_conformal_quantile(arr, 0.90), 4),
                    "q80_bps": round(finite_sample_conformal_quantile(arr, 0.80), 4),
                }
                for k, arr in cal_state["by_rating_bucket"].items()
            },
            "liquidity_tier": {
                k: {
                    "count": int(len(arr)),
                    "sufficient": bool(len(arr) >= MIN_CALIBRATION_STRATUM_SAMPLES),
                    "q90_bps": round(finite_sample_conformal_quantile(arr, 0.90), 4),
                    "q80_bps": round(finite_sample_conformal_quantile(arr, 0.80), 4),
                }
                for k, arr in cal_state["by_liquidity_tier"].items()
            },
            "rating_x_liquidity": {
                k: {
                    "count": int(len(arr)),
                    "sufficient": bool(len(arr) >= MIN_CALIBRATION_STRATUM_SAMPLES),
                    "q90_bps": round(finite_sample_conformal_quantile(arr, 0.90), 4),
                    "q80_bps": round(finite_sample_conformal_quantile(arr, 0.80), 4),
                }
                for k, arr in cal_state["by_rating_liquidity"].items()
            },
        }

        diagnostics: dict[str, Any] = {
            "calibration_version": self.CALIBRATION_VERSION,
            "calibration_method": "hierarchical_mondrian_rating_liquidity",
            "min_stratum_samples": MIN_CALIBRATION_STRATUM_SAMPLES,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "runtime_versions": {
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "pandas_version": pd.__version__,
                "sklearn_version": sklearn.__version__,
                "xgboost_version": xgboost.__version__,
            },
            "n_bootstraps": self.n_bootstraps,
            "calibration_sample_size": int(len(cal_df)),
            "calibration_dates": sorted(cal_dates),
            "test_set_leakage_verified": True,
            "conformal_quantiles_bps": conformal_quantiles,
            "stratum_quantiles_bps": stratum_quantiles_90,
            "ood_profile_summary": {
                "z_dist_p95": ood_profile.z_dist_p95,
                "z_dist_p99": ood_profile.z_dist_p99,
                "warning_threshold": ood_profile.warning_threshold,
                "abstain_threshold": ood_profile.abstain_threshold,
                "seen_issuers_count": len(ood_profile.seen_issuers),
                "seen_sectors": sorted(ood_profile.seen_sectors),
            },
            "exchangeability_caveat": EXCHANGEABILITY_CAVEAT,
            "regimes": {
                "iid_test": iid_diag,
                "future_time_seen_issuers": future_diag,
                "unseen_issuers": unseen_diag,
                "simulated_stress_periods": stress_diag,
            },
        }
        (uncertainty_dir / "uncertainty_metadata.json").write_text(
            json.dumps(diagnostics, indent=2), encoding="utf-8"
        )

        return UncertaintyTrainingResult(
            calibration_version=self.CALIBRATION_VERSION,
            uncertainty_dir=uncertainty_dir,
            diagnostics=diagnostics,
        )

    def _evaluate_iid_split(self, train_period_df: pd.DataFrame, *, seed: int) -> dict[str, Any]:
        """Evaluate split-conformal coverage under genuine IID exchangeability (fit / cal / test)."""
        rng = np.random.default_rng(seed + 101)
        perm = rng.permutation(len(train_period_df))
        n_fit = int(0.60 * len(perm))
        n_cal = int(0.20 * len(perm))

        fit_df = train_period_df.iloc[perm[:n_fit]]
        cal_df = train_period_df.iloc[perm[n_fit : n_fit + n_cal]]
        iid_test_df = train_period_df.iloc[perm[n_fit + n_cal :]]

        iid_pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=240,
                        learning_rate=0.05,
                        max_depth=6,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        random_state=seed,
                        n_jobs=4,
                    ),
                ),
            ]
        )
        iid_pipe.fit(
            prepare_feature_frame(fit_df),
            fit_df["true_total_spread_bps"].to_numpy(dtype=np.float64),
        )
        cal_preds = np.asarray(iid_pipe.predict(prepare_feature_frame(cal_df)), dtype=np.float64)
        cal_res = build_conformal_calibration_state(
            cal_df,
            np.abs(cal_df["true_total_spread_bps"].to_numpy(dtype=np.float64) - cal_preds),
        )
        test_preds = np.asarray(
            iid_pipe.predict(prepare_feature_frame(iid_test_df)), dtype=np.float64
        )
        return evaluate_coverage_diagnostics(
            eval_df=iid_test_df,
            y_true=iid_test_df["true_total_spread_bps"].to_numpy(dtype=np.float64),
            y_pred=test_preds,
            sorted_cal_residuals=cal_res,
        )


class UncertaintyCalibrationEngine:
    """Produces bootstrap epistemic uncertainty, calibrated conformal intervals, OOD, and abstentions."""

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        spread_engine: SpreadPredictionEngine | None = None,
        pricing_engine: DeterministicPricingEngine | None = None,
        comparable_engine: ComparableBondEngine | None = None,
        monitoring_engine: ModelMonitoringEngine | None = None,
        risk_engine: RiskValidationEngine | None = None,
    ) -> None:
        self._explicit_model_dir = model_dir
        self._pricing_engine = pricing_engine or DeterministicPricingEngine()
        self._comparable_engine = comparable_engine or ComparableBondEngine(
            pricing_engine=self._pricing_engine
        )
        self._spread_engine = spread_engine or SpreadPredictionEngine(
            model_dir=model_dir,
            pricing_engine=self._pricing_engine,
            comparable_engine=self._comparable_engine,
        )
        self._monitoring_engine = monitoring_engine or ModelMonitoringEngine()
        self._risk_engine = risk_engine or RiskValidationEngine()

        self._lock = threading.RLock()
        self._loaded_uncertainty_dir: Path | None = None
        self._bootstrap_models: list[Pipeline] = []
        self._cal_residuals: np.ndarray | None = None
        self._cal_state: dict[str, Any] | np.ndarray | None = None
        self._ood_profile: OODReferenceProfile | None = None
        self._uncertainty_meta: dict[str, Any] = {}

    def _ensure_loaded(self) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            ml_meta = self._spread_engine.ensure_loaded()
            model_dir = self._spread_engine._resolve_model_dir()
            unc_dir = model_dir / "uncertainty"
            if (
                self._loaded_uncertainty_dir == unc_dir
                and self._cal_residuals is not None
                and self._ood_profile is not None
            ):
                return ml_meta, self._uncertainty_meta

            boot_path = unc_dir / "bootstrap_ensemble.joblib"
            res_path = unc_dir / "conformal_residuals.joblib"
            ood_path = unc_dir / "ood_profile.joblib"
            meta_path = unc_dir / "uncertainty_metadata.json"

            if not (
                boot_path.exists() and res_path.exists() and ood_path.exists() and meta_path.exists()
            ):
                raise ModelNotTrainedError(
                    f"Uncertainty calibration artifacts not found at '{unc_dir}'.",
                    details={"uncertainty_dir": str(unc_dir)},
                )

            try:
                boot_models = joblib.load(boot_path)
                loaded_cal = joblib.load(res_path)
                if isinstance(loaded_cal, dict) and "global" in loaded_cal:
                    cal_state: dict[str, Any] | np.ndarray = loaded_cal
                    cal_residuals = np.asarray(loaded_cal["global"], dtype=np.float64)
                else:
                    cal_residuals = np.asarray(loaded_cal, dtype=np.float64)
                    cal_state = cal_residuals
                ood_profile = joblib.load(ood_path)
                unc_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ModelNotTrainedError(
                    f"Corrupted uncertainty calibration artifacts at '{unc_dir}': {type(exc).__name__}.",
                    details={"uncertainty_dir": str(unc_dir), "error": str(exc)},
                ) from exc

            self._bootstrap_models = boot_models
            self._cal_residuals = cal_residuals
            self._cal_state = cal_state
            self._ood_profile = ood_profile
            self._uncertainty_meta = unc_meta
            self._loaded_uncertainty_dir = unc_dir
            return ml_meta, self._uncertainty_meta

    def resolve_quantile_for_request(
        self,
        request: ValuationPredictRequest,
        nominal_coverage: float,
    ) -> tuple[float, int, str, bool, str | None]:
        """Resolve group-conditional conformal quantile and sample sufficiency for request."""
        state = self._cal_state if self._cal_state is not None else self._cal_residuals
        assert state is not None
        return resolve_group_conformal_quantile(
            state,
            credit_rating=request.instrument.credit_rating.value,
            liquidity_tier=request.instrument.liquidity_tier.value,
            nominal_coverage=nominal_coverage,
        )

    def assess_uncertainty(
        self, request: ValuationPredictRequest
    ) -> ValuationUncertaintyResponse:
        """Execute full uncertainty quantification, price-level conformal bounds, and abstention."""
        ml_meta, unc_meta = self._ensure_loaded()
        assert self._cal_residuals is not None
        assert self._ood_profile is not None

        inst = request.instrument
        curve = request.market_snapshot.benchmark_curve
        warnings: list[str] = []
        settings = get_settings()

        # 0. Pre-pricing structural abstention guard (unsupported instrument types / embedded options)
        early_abstentions: list[str] = []
        if inst.coupon_type not in (CouponType.FIXED, CouponType.ZERO_COUPON):
            early_abstentions.append(
                f"Unsupported coupon_type '{inst.coupon_type}' for deterministic DCF valuation."
            )
        if inst.is_callable or inst.is_putable:
            early_abstentions.append(
                "Embedded call/put optionality is not supported by the non-callable DCF engine."
            )
        if early_abstentions:
            return self._build_abstained_response(
                request=request,
                abstention_reasons=early_abstentions,
                ood_profile=self._ood_profile,
                ml_meta=ml_meta,
                unc_meta=unc_meta,
                comparable_count=0,
                min_comparable_distance=None,
                bootstrap_diag=None,
                warnings=[],
                settings_version=settings.app_version,
            )

        # 1. Deterministic risk-free duration & benchmark yield
        try:
            risk_free = self._pricing_engine.price(
                BondPricingRequest(
                    instrument=inst,
                    settlement_date=request.valuation_date,
                    discount_mode=DiscountingMode.YIELD_CURVE,
                    yield_curve=curve,
                    spread_bps=0.0,
                )
            )
            warnings.extend(risk_free.warnings)

            ttm_years = (inst.maturity_date - request.valuation_date).days / 365.0
            curve_model = YieldCurveModel(curve)
            bench_rate, bench_warn = curve_model.rate_at(ttm_years)
            if bench_warn:
                warnings.append(bench_warn)
        except (CurveExtrapolationError, InvalidInstrumentError) as exc:
            reason = f"Critical market/instrument limitation: {exc.message}"
            return self._build_abstained_response(
                request=request,
                abstention_reasons=[reason],
                ood_profile=self._ood_profile,
                ml_meta=ml_meta,
                unc_meta=unc_meta,
                comparable_count=0,
                min_comparable_distance=None,
                bootstrap_diag=None,
                warnings=[reason],
                settings_version=settings.app_version,
            )

        # 2. Comparable peers
        comp_resp = self._comparable_engine.search(
            ComparableSearchRequest(
                instrument=inst,
                valuation_date=request.valuation_date,
                top_k=request.top_k_comparables,
                target_modified_duration=risk_free.modified_duration,
                benchmark_curve=curve,
                candidates=request.candidates,
            )
        )
        comp_count = len(comp_resp.comparables)
        comp_spread = comp_resp.spread_estimate.estimated_total_spread_bps
        comp_avg_dist = (
            float(np.mean([c.distance for c in comp_resp.comparables])) if comp_count > 0 else None
        )
        min_comp_dist = comp_resp.report.min_peer_distance

        # 3. Feature row (ordered)
        row_df = build_single_feature_row(
            coupon_rate=inst.coupon_rate,
            time_to_maturity_years=ttm_years,
            modified_duration=risk_free.modified_duration,
            credit_rating=inst.credit_rating.value,
            benchmark_yield_pct=bench_rate * 100.0,
            market_volatility_index=request.market_snapshot.market_volatility_index,
            comparable_spread_bps=comp_spread,
            comparable_count=comp_count,
            comparable_avg_distance=comp_avg_dist,
            trade_count_30d=request.trade_count_30d,
            days_since_last_trade=request.days_since_last_trade,
            bid_ask_spread_bps=request.bid_ask_spread_bps,
            outstanding_amount=(
                float(inst.outstanding_amount) if inst.outstanding_amount is not None else None
            ),
            is_stale_observation=request.is_stale_observation,
            sector=inst.sector,
            seniority=inst.seniority.value,
            currency=inst.currency,
            liquidity_tier=inst.liquidity_tier.value,
            frequency=inst.frequency.value,
        )

        # 4. Point prediction & Bootstrap epistemic diagnostics
        point_spread_bps, _, _, _ = self._spread_engine.predict_point_and_components(row_df)

        boot_preds = np.array(
            [max(0.0, float(m.predict(row_df)[0])) for m in self._bootstrap_models],
            dtype=np.float64,
        )
        boot_mean = round(float(np.mean(boot_preds)), 4)
        boot_std = round(float(np.std(boot_preds, ddof=1)) if len(boot_preds) > 1 else 0.0, 4)
        boot_quantiles = {
            f"q{int(q * 100):02d}": round(float(np.quantile(boot_preds, q)), 4)
            for q in (0.05, 0.25, 0.50, 0.75, 0.95)
        }
        bootstrap_diag = BootstrapUncertaintyDiagnostics(
            ensemble_size=len(self._bootstrap_models),
            ensemble_mean_spread_bps=boot_mean,
            ensemble_std_spread_bps=boot_std,
            quantiles_bps=boot_quantiles,
        )

        # 5. Group-conditional conformal quantile check at 90% for reliability screening
        q90, _, _, cal_sufficient, cal_warn = self.resolve_quantile_for_request(request, 0.90)

        # 6. OOD & Reliability Assessment (with Abstention check)
        ood_assessment, abstained, abstention_reasons = (
            self._monitoring_engine.assess_ood_and_reliability(
                feature_row=row_df,
                issuer_id=inst.issuer_id,
                sector=inst.sector,
                currency=inst.currency,
                coupon_type=inst.coupon_type,
                is_callable=inst.is_callable,
                is_putable=inst.is_putable,
                credit_rating=inst.credit_rating,
                days_since_last_trade=request.days_since_last_trade,
                is_stale_observation=request.is_stale_observation,
                comparable_count=comp_count,
                min_comparable_distance=min_comp_dist,
                ensemble_std_bps=boot_std,
                conformal_90_half_width_bps=q90,
                profile=self._ood_profile,
                calibration_sample_sufficient=cal_sufficient,
                calibration_stratum_warning=cal_warn,
            )
        )
        warnings.extend(ood_assessment.warnings)

        settings = get_settings()
        if abstained:
            return ValuationUncertaintyResponse(
                instrument_id=inst.instrument_id,
                valuation_date=request.valuation_date,
                abstained=True,
                abstention_reasons=abstention_reasons,
                reliability_status="ABSTAIN",
                point_spread_bps=None,
                point_clean_price=None,
                point_dirty_price=None,
                point_ytm_pct=None,
                bootstrap_uncertainty=bootstrap_diag,
                conformal_intervals=[],
                ood_assessment=ood_assessment,
                calibration_version=str(unc_meta["calibration_version"]),
                model_version=str(ml_meta["model_version"]),
                exchangeability_caveat=EXCHANGEABILITY_CAVEAT,
                data_quality_warnings=list(dict.fromkeys(warnings)),
                audit=AuditMetadata(
                    engine_version=settings.app_version,
                    model_version=str(ml_meta["model_version"]),
                    calibrator_version=str(unc_meta["calibration_version"]),
                    data_snapshot_id=request.market_snapshot.snapshot_id,
                ),
            )

        # 7. Propagate point & calibrated spread bounds through DeterministicPricingEngine
        point_pricing = self._pricing_engine.price(
            BondPricingRequest(
                instrument=inst,
                settlement_date=request.valuation_date,
                discount_mode=DiscountingMode.YIELD_CURVE,
                yield_curve=curve,
                spread_bps=point_spread_bps,
            )
        )
        warnings.extend(point_pricing.warnings)

        intervals: list[CalibratedIntervalLevel] = []
        for lvl in sorted(set(request.confidence_levels)):
            q_val, n_stratum, stratum_lbl, suff, _ = self.resolve_quantile_for_request(request, lvl)
            low_spread = max(0.0, round(point_spread_bps - q_val, 4))
            high_spread = round(point_spread_bps + q_val, 4)

            # Higher spread -> lower bond price, higher YTM; lower spread -> higher price, lower YTM
            low_price_res = self._pricing_engine.price(
                BondPricingRequest(
                    instrument=inst,
                    settlement_date=request.valuation_date,
                    discount_mode=DiscountingMode.YIELD_CURVE,
                    yield_curve=curve,
                    spread_bps=high_spread,
                )
            )
            high_price_res = self._pricing_engine.price(
                BondPricingRequest(
                    instrument=inst,
                    settlement_date=request.valuation_date,
                    discount_mode=DiscountingMode.YIELD_CURVE,
                    yield_curve=curve,
                    spread_bps=low_spread,
                )
            )

            intervals.append(
                CalibratedIntervalLevel(
                    nominal_coverage=lvl,
                    conformal_quantile_bps=round(q_val, 4),
                    calibration_sample_size=n_stratum,
                    calibration_stratum=stratum_lbl,
                    calibration_sample_sufficient=suff,
                    lower_spread_bps=low_spread,
                    point_spread_bps=round(point_spread_bps, 4),
                    upper_spread_bps=high_spread,
                    lower_clean_price=low_price_res.clean_price,
                    point_clean_price=point_pricing.clean_price,
                    upper_clean_price=high_price_res.clean_price,
                    lower_dirty_price=low_price_res.dirty_price,
                    point_dirty_price=point_pricing.dirty_price,
                    upper_dirty_price=high_price_res.dirty_price,
                    lower_ytm_pct=high_price_res.ytm_pct,
                    point_ytm_pct=point_pricing.ytm_pct,
                    upper_ytm_pct=low_price_res.ytm_pct,
                )
            )

        risk_warnings = self._risk_engine.validate_price_and_intervals(
            pricing=point_pricing, intervals=intervals
        )
        warnings.extend(risk_warnings)

        return ValuationUncertaintyResponse(
            instrument_id=inst.instrument_id,
            valuation_date=request.valuation_date,
            abstained=False,
            abstention_reasons=[],
            reliability_status=ood_assessment.reliability_status,
            point_spread_bps=round(point_spread_bps, 4),
            point_clean_price=point_pricing.clean_price,
            point_dirty_price=point_pricing.dirty_price,
            point_ytm_pct=point_pricing.ytm_pct,
            bootstrap_uncertainty=bootstrap_diag,
            conformal_intervals=intervals,
            ood_assessment=ood_assessment,
            calibration_version=str(unc_meta["calibration_version"]),
            model_version=str(ml_meta["model_version"]),
            exchangeability_caveat=EXCHANGEABILITY_CAVEAT,
            data_quality_warnings=list(dict.fromkeys(warnings)),
            audit=AuditMetadata(
                engine_version=settings.app_version,
                model_version=str(ml_meta["model_version"]),
                calibrator_version=str(unc_meta["calibration_version"]),
                data_snapshot_id=request.market_snapshot.snapshot_id,
            ),
        )

    def build_full_report(
        self, request: ValuationPredictRequest
    ) -> FullValuationReportResponse:
        """Combine deterministic pricing, comparables, ML inference, and calibrated uncertainty."""
        uncertainty = self.assess_uncertainty(request)
        curve = request.market_snapshot.benchmark_curve

        if uncertainty.abstained:
            # Never fabricate valuation figures when abstaining; include risk-free/comparables only if valid
            risk_free: DeterministicValuationResult | None = None
            comp_analysis = None
            try:
                risk_free = self._pricing_engine.price_risk_free(
                    request.instrument, request.valuation_date, curve
                )
                comp_analysis = self._comparable_engine.search(
                    ComparableSearchRequest(
                        instrument=request.instrument,
                        valuation_date=request.valuation_date,
                        top_k=request.top_k_comparables,
                        target_modified_duration=risk_free.modified_duration,
                        benchmark_curve=curve,
                        candidates=request.candidates,
                    )
                )
            except (CurveExtrapolationError, InvalidInstrumentError):
                risk_free = None
                comp_analysis = None

            return FullValuationReportResponse(
                instrument_id=request.instrument.instrument_id,
                valuation_date=request.valuation_date,
                abstained=True,
                abstention_reasons=uncertainty.abstention_reasons,
                reliability_status="ABSTAIN",
                deterministic_risk_free=risk_free,
                comparable_analysis=comp_analysis,
                ml_valuation=None,
                uncertainty=uncertainty,
                audit=uncertainty.audit,
            )

        risk_free = self._pricing_engine.price_risk_free(
            request.instrument, request.valuation_date, curve
        )
        comp_analysis = self._comparable_engine.search(
            ComparableSearchRequest(
                instrument=request.instrument,
                valuation_date=request.valuation_date,
                top_k=request.top_k_comparables,
                target_modified_duration=risk_free.modified_duration,
                benchmark_curve=curve,
                candidates=request.candidates,
            )
        )
        ml_valuation = self._spread_engine.predict_valuation(request)

        return FullValuationReportResponse(
            instrument_id=request.instrument.instrument_id,
            valuation_date=request.valuation_date,
            abstained=False,
            abstention_reasons=[],
            reliability_status=uncertainty.reliability_status,
            deterministic_risk_free=risk_free,
            comparable_analysis=comp_analysis,
            ml_valuation=ml_valuation,
            uncertainty=uncertainty,
            audit=uncertainty.audit,
        )

    @staticmethod
    def _build_abstained_response(
        *,
        request: ValuationPredictRequest,
        abstention_reasons: list[str],
        ood_profile: OODReferenceProfile,
        ml_meta: dict[str, Any],
        unc_meta: dict[str, Any],
        comparable_count: int,
        min_comparable_distance: float | None,
        bootstrap_diag: BootstrapUncertaintyDiagnostics | None,
        warnings: list[str],
        settings_version: str,
    ) -> ValuationUncertaintyResponse:
        inst = request.instrument
        ood = OODAssessment(
            is_ood=True,
            ood_score=ood_profile.abstain_threshold,
            ood_warning_threshold=ood_profile.warning_threshold,
            ood_abstain_threshold=ood_profile.abstain_threshold,
            out_of_range_features=[],
            unseen_issuer=bool(inst.issuer_id is None or inst.issuer_id not in ood_profile.seen_issuers),
            unseen_sector=inst.sector not in ood_profile.seen_sectors,
            stale_market_data=bool(request.is_stale_observation),
            comparable_count=comparable_count,
            min_comparable_distance=min_comparable_distance,
            reliability_status="ABSTAIN",
            reliability_rationale=abstention_reasons,
            warnings=warnings,
        )
        return ValuationUncertaintyResponse(
            instrument_id=inst.instrument_id,
            valuation_date=request.valuation_date,
            abstained=True,
            abstention_reasons=abstention_reasons,
            reliability_status="ABSTAIN",
            point_spread_bps=None,
            point_clean_price=None,
            point_dirty_price=None,
            point_ytm_pct=None,
            bootstrap_uncertainty=bootstrap_diag,
            conformal_intervals=[],
            ood_assessment=ood,
            calibration_version=str(unc_meta["calibration_version"]),
            model_version=str(ml_meta["model_version"]),
            exchangeability_caveat=EXCHANGEABILITY_CAVEAT,
            data_quality_warnings=list(dict.fromkeys(warnings)),
            audit=AuditMetadata(
                engine_version=settings_version,
                model_version=str(ml_meta["model_version"]),
                calibrator_version=str(unc_meta["calibration_version"]),
                data_snapshot_id=request.market_snapshot.snapshot_id,
            ),
        )
