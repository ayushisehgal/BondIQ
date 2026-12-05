"""Model training, validation-based selection, evaluation, and artifact versioning."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from app.ml.explainability import CAUSALITY_DISCLAIMER, compute_global_shap_importance
from app.ml.features import (
    ALL_FEATURE_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    build_preprocessor,
    create_chronological_issuer_splits,
    enrich_splits_with_point_in_time_comparables,
    prepare_feature_frame,
)
from app.schemas.common import CompoundingFrequency, CreditRating
from app.services.market_data import YieldCurveModel
from app.services.synthetic_market import (
    RATING_NOTCH_MAP,
    _fast_dcf_price_and_duration,
    build_synthetic_benchmark_curve,
)
from app.valuation.conventions import periods_per_year


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae_bps": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_bps": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 6),
    }


def _compute_price_errors(
    df_subset: pd.DataFrame,
    pred_total_spread_bps: np.ndarray,
) -> dict[str, float]:
    """Price predicted spreads deterministically and compare against ground-truth clean price."""
    curve_cache: dict[tuple[str, str], YieldCurveModel] = {}
    errors: list[float] = []

    for row, pred_spread in zip(df_subset.to_dict(orient="records"), pred_total_spread_bps):
        ccy = str(row["currency"])
        obs_date_str = str(row["observation_date"])
        cache_key = (ccy, obs_date_str)
        if cache_key not in curve_cache:
            # Reconstruct curve matching benchmark_yield_pct anchor at row's tenor
            base_curve = build_synthetic_benchmark_curve(
                ccy, pd.Timestamp(obs_date_str).date()
            )
            curve_model = YieldCurveModel(base_curve)
            curve_cache[cache_key] = curve_model
        curve_model = curve_cache[cache_key]

        # Shift curve level so benchmark yield matches row's observed benchmark_yield_pct
        ttm = float(row["time_to_maturity_years"])
        raw_bench, _ = curve_model.rate_at(min(max(ttm, curve_model.min_tenor), curve_model.max_tenor))
        obs_bench = float(row["benchmark_yield_pct"]) / 100.0
        level_diff_bps = (obs_bench - raw_bench) * 10_000.0

        freq = CompoundingFrequency(str(row["frequency"]))
        m_periods = periods_per_year(freq) or 1
        issue_d = pd.Timestamp(str(row["issue_date"])).date()
        obs_d = pd.Timestamp(obs_date_str).date()
        accrued_approx = (
            0.0
            if freq == CompoundingFrequency.ZERO
            else float(row["face_value"])
            * float(row["coupon_rate"])
            * (((obs_d - issue_d).days % max(1, int(365 / m_periods))) / 365.0)
        )

        _, pred_clean, _, _ = _fast_dcf_price_and_duration(
            face_value=float(row["face_value"]),
            coupon_rate=float(row["coupon_rate"]),
            freq=freq,
            ttm_years=ttm,
            curve_model=curve_model,
            total_spread_bps=float(pred_spread) + level_diff_bps,
            accrued_interest=accrued_approx,
        )
        errors.append(pred_clean - float(row["true_fair_clean_price"]))

    err_arr = np.asarray(errors, dtype=np.float64)
    return {
        "price_mae": round(float(np.mean(np.abs(err_arr))), 4),
        "price_rmse": round(float(np.sqrt(np.mean(err_arr**2))), 4),
    }


def _stratified_errors(
    df_subset: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, dict[str, float | int]]]:
    eval_df = pd.DataFrame(
        {
            "err": y_pred - y_true,
            "rating_bucket": df_subset["credit_rating"].astype(str).map(_rating_bucket),
            "maturity_bucket": df_subset["time_to_maturity_years"].astype(float).map(_maturity_bucket),
            "liquidity_tier": df_subset["liquidity_tier"].astype(str),
        }
    )

    breakdown: dict[str, dict[str, dict[str, float | int]]] = {}
    for group_col in ("rating_bucket", "maturity_bucket", "liquidity_tier"):
        group_map: dict[str, dict[str, float | int]] = {}
        for grp_name, grp in eval_df.groupby(group_col, sort=True):
            errs = grp["err"].to_numpy(dtype=np.float64)
            group_map[str(grp_name)] = {
                "count": int(len(errs)),
                "mae_bps": round(float(np.mean(np.abs(errs))), 4),
                "rmse_bps": round(float(np.sqrt(np.mean(errs**2))), 4),
            }
        breakdown[group_col] = group_map
    return breakdown


def _build_candidate_models(seed: int) -> dict[str, tuple[bool, Any]]:
    """Return mapping model_name -> (scale_numeric, estimator)."""
    return {
        "simple_baseline": (False, DummyRegressor(strategy="median")),
        "linear_regression": (True, LinearRegression()),
        "random_forest": (
            False,
            RandomForestRegressor(
                n_estimators=180,
                max_depth=14,
                min_samples_leaf=3,
                random_state=seed,
                n_jobs=-1,
            ),
        ),
        "gradient_boosting": (
            False,
            GradientBoostingRegressor(
                n_estimators=220,
                learning_rate=0.06,
                max_depth=5,
                random_state=seed,
            ),
        ),
        "xgboost": (
            False,
            XGBRegressor(
                n_estimators=320,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                random_state=seed,
                n_jobs=4,
            ),
        ),
    }


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Summary of completed training experiments and saved artifact location."""

    model_version: str
    artifact_dir: Path
    metadata: dict[str, Any]


class SpreadModelTrainer:
    """Trains, compares, explains, and versions BondIQ spread prediction pipelines."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def train_and_evaluate(
        self,
        *,
        market_csv_path: Path,
        ground_truth_csv_path: Path,
        artifacts_root: Path,
        model_version: str = "bondiq-spread-v1.0.0",
    ) -> TrainingResult:
        """Run full leakage-free training, validation selection, and serialization."""
        market_df = pd.read_csv(market_csv_path)
        truth_df = pd.read_csv(ground_truth_csv_path)

        # Merge observable market panel & ground truth first, partition chronologically & by issuer,
        # and THEN compute strictly causal split-scoped comparable features (zero future/unseen leakage).
        merged_base = market_df.merge(
            truth_df,
            on=["observation_id", "instrument_id", "observation_date"],
            how="inner",
            validate="one_to_one",
        )
        raw_splits = create_chronological_issuer_splits(merged_base, seed=self.seed)
        splits = enrich_splits_with_point_in_time_comparables(raw_splits)

        x_train = prepare_feature_frame(splits.train_df)
        x_val = prepare_feature_frame(splits.val_df)
        x_test_seen = prepare_feature_frame(splits.test_seen_df)
        x_test_unseen = prepare_feature_frame(splits.test_unseen_issuer_df)

        experiments: dict[str, Any] = {}
        selected_pipelines: dict[str, Pipeline] = {}
        selected_names: dict[str, str] = {}

        targets = [
            ("total_spread", "true_total_spread_bps", True),
            ("credit_spread", "true_credit_spread_bps", False),
            ("liquidity_spread", "true_liquidity_spread_bps", False),
        ]

        for exp_name, target_col, compute_price_err in targets:
            y_train = splits.train_df[target_col].to_numpy(dtype=np.float64)
            y_val = splits.val_df[target_col].to_numpy(dtype=np.float64)
            y_test_seen = splits.test_seen_df[target_col].to_numpy(dtype=np.float64)
            y_test_unseen = splits.test_unseen_issuer_df[target_col].to_numpy(dtype=np.float64)

            train_median = float(np.median(y_train))
            model_results: dict[str, Any] = {}
            fitted_pipelines: dict[str, Pipeline] = {}

            # Evaluate Comparable Baseline directly for total_spread
            if exp_name == "total_spread":
                model_results["comparable_baseline"] = self._eval_comparable_baseline(
                    x_val=x_val,
                    y_val=y_val,
                    val_df=splits.val_df,
                    x_test_seen=x_test_seen,
                    y_test_seen=y_test_seen,
                    test_seen_df=splits.test_seen_df,
                    x_test_unseen=x_test_unseen,
                    y_test_unseen=y_test_unseen,
                    test_unseen_df=splits.test_unseen_issuer_df,
                    fallback_median=train_median,
                )

            for model_name, (scale_num, estimator) in _build_candidate_models(self.seed).items():
                pipe = Pipeline(
                    steps=[
                        ("prep", build_preprocessor(scale_numeric=scale_num)),
                        ("model", estimator),
                    ]
                )
                pipe.fit(x_train, y_train)
                fitted_pipelines[model_name] = pipe

                pred_val = pipe.predict(x_val)
                pred_seen = pipe.predict(x_test_seen)
                pred_unseen = pipe.predict(x_test_unseen)

                val_metrics = _compute_regression_metrics(y_val, pred_val)
                seen_metrics = _compute_regression_metrics(y_test_seen, pred_seen)
                unseen_metrics = _compute_regression_metrics(y_test_unseen, pred_unseen)

                if compute_price_err:
                    val_metrics.update(_compute_price_errors(splits.val_df, pred_val))
                    seen_metrics.update(_compute_price_errors(splits.test_seen_df, pred_seen))
                    unseen_metrics.update(
                        _compute_price_errors(splits.test_unseen_issuer_df, pred_unseen)
                    )

                model_results[model_name] = {
                    "validation": val_metrics,
                    "test_seen_issuers": seen_metrics,
                    "test_unseen_issuers": unseen_metrics,
                }

            # Select best ML model strictly by lowest validation RMSE
            ml_candidates = [
                name
                for name in ("linear_regression", "random_forest", "gradient_boosting", "xgboost")
            ]
            best_name = min(
                ml_candidates,
                key=lambda name: model_results[name]["validation"]["rmse_bps"],
            )
            best_pipe = fitted_pipelines[best_name]
            selected_pipelines[exp_name] = best_pipe
            selected_names[exp_name] = best_name

            best_pred_seen = best_pipe.predict(x_test_seen)
            best_pred_unseen = best_pipe.predict(x_test_unseen)

            experiments[exp_name] = {
                "target_column": target_col,
                "selected_model": best_name,
                "selection_criterion": "minimum_validation_rmse_bps",
                "models": model_results,
                "best_model_stratified_test_seen": _stratified_errors(
                    splits.test_seen_df, y_test_seen, best_pred_seen
                ),
                "best_model_stratified_test_unseen_issuers": _stratified_errors(
                    splits.test_unseen_issuer_df, y_test_unseen, best_pred_unseen
                ),
            }

        # Compute SHAP global importance for primary total_spread model
        primary_pipe = selected_pipelines["total_spread"]
        prep = primary_pipe.named_steps["prep"]
        bg_sample_df = x_train.iloc[: min(150, len(x_train))]
        bg_trans = np.asarray(prep.transform(bg_sample_df), dtype=np.float64)
        eval_sample_df = x_val.iloc[: min(400, len(x_val))]
        global_shap = compute_global_shap_importance(
            primary_pipe, eval_sample_df, background_trans=bg_trans
        )

        # Evaluate additive composite (credit_spread + liquidity_spread) for exact identity coherence
        credit_pipe = selected_pipelines["credit_spread"]
        liq_pipe = selected_pipelines["liquidity_spread"]
        add_val = np.maximum(0.0, credit_pipe.predict(x_val)) + np.maximum(
            0.0, liq_pipe.predict(x_val)
        )
        add_seen = np.maximum(0.0, credit_pipe.predict(x_test_seen)) + np.maximum(
            0.0, liq_pipe.predict(x_test_seen)
        )
        add_unseen = np.maximum(0.0, credit_pipe.predict(x_test_unseen)) + np.maximum(
            0.0, liq_pipe.predict(x_test_unseen)
        )
        y_tot_val = splits.val_df["true_total_spread_bps"].to_numpy(dtype=np.float64)
        y_tot_seen = splits.test_seen_df["true_total_spread_bps"].to_numpy(dtype=np.float64)
        y_tot_unseen = splits.test_unseen_issuer_df["true_total_spread_bps"].to_numpy(
            dtype=np.float64
        )
        add_val_metrics = _compute_regression_metrics(y_tot_val, add_val)
        add_val_metrics.update(_compute_price_errors(splits.val_df, add_val))
        add_seen_metrics = _compute_regression_metrics(y_tot_seen, add_seen)
        add_seen_metrics.update(_compute_price_errors(splits.test_seen_df, add_seen))
        add_unseen_metrics = _compute_regression_metrics(y_tot_unseen, add_unseen)
        add_unseen_metrics.update(_compute_price_errors(splits.test_unseen_issuer_df, add_unseen))
        experiments["total_spread"]["models"]["additive_credit_plus_liquidity"] = {
            "validation": add_val_metrics,
            "test_seen_issuers": add_seen_metrics,
            "test_unseen_issuers": add_unseen_metrics,
        }

        has_decomposed_targets = (
            "true_credit_spread_bps" in truth_df.columns
            and "true_liquidity_spread_bps" in truth_df.columns
            and int(market_df["liquidity_tier"].nunique()) >= 2
        )

        # Persist versioned artifacts
        model_dir = artifacts_root / model_version
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(selected_pipelines["total_spread"], model_dir / "total_spread_pipeline.joblib")
        joblib.dump(selected_pipelines["credit_spread"], model_dir / "credit_spread_pipeline.joblib")
        joblib.dump(
            selected_pipelines["liquidity_spread"], model_dir / "liquidity_spread_pipeline.joblib"
        )
        joblib.dump(bg_trans, model_dir / "shap_background.joblib")

        metadata: dict[str, Any] = {
            "model_version": model_version,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_columns": list(ALL_FEATURE_COLUMNS),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seed": self.seed,
            "runtime_versions": {
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "pandas_version": pd.__version__,
                "sklearn_version": sklearn.__version__,
                "xgboost_version": xgboost.__version__,
            },
            "selected_algorithms": selected_names,
            "additive_decomposition": {
                "supported": bool(has_decomposed_targets),
                "formula": "total_spread_bps = credit_spread_bps + liquidity_spread_bps",
                "credit_algorithm": selected_names["credit_spread"],
                "liquidity_algorithm": selected_names["liquidity_spread"],
                "limitation": (
                    "Separate credit and liquidity spread identification is supported here solely "
                    "because training uses decomposed ground-truth targets across multiple liquidity "
                    "tiers; on market datasets without component labels or multi-tier liquidity variation, "
                    "credit vs liquidity separation is not statistically identifiable."
                ),
            },
            "dataset_fingerprints": {
                "market_csv": market_csv_path.name,
                "market_csv_sha256": _sha256_file(market_csv_path),
                "ground_truth_csv": ground_truth_csv_path.name,
                "ground_truth_csv_sha256": _sha256_file(ground_truth_csv_path),
            },
            "split_methodology": splits.split_summary,
            "experiments": experiments,
            "global_shap_importance_total_spread": global_shap,
            "shap_causality_disclaimer": CAUSALITY_DISCLAIMER,
            "identification_note": (
                "Enforces exact additivity total_spread_bps = credit_spread_bps + liquidity_spread_bps "
                "using component estimators trained on decomposed ground-truth spreads."
            ),
        }

        (model_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        latest_pointer = {"latest_model_version": model_version}
        (artifacts_root / "latest.json").write_text(
            json.dumps(latest_pointer, indent=2), encoding="utf-8"
        )

        return TrainingResult(
            model_version=model_version,
            artifact_dir=model_dir,
            metadata=metadata,
        )

    @staticmethod
    def _eval_comparable_baseline(
        *,
        x_val: pd.DataFrame,
        y_val: np.ndarray,
        val_df: pd.DataFrame,
        x_test_seen: pd.DataFrame,
        y_test_seen: np.ndarray,
        test_seen_df: pd.DataFrame,
        x_test_unseen: pd.DataFrame,
        y_test_unseen: np.ndarray,
        test_unseen_df: pd.DataFrame,
        fallback_median: float,
    ) -> dict[str, Any]:
        def _predict_comp(x_df: pd.DataFrame) -> np.ndarray:
            vals = x_df["comparable_spread_bps"].to_numpy(dtype=np.float64)
            return np.where(np.isfinite(vals), vals, fallback_median)

        p_val = _predict_comp(x_val)
        p_seen = _predict_comp(x_test_seen)
        p_unseen = _predict_comp(x_test_unseen)

        m_val = _compute_regression_metrics(y_val, p_val)
        m_val.update(_compute_price_errors(val_df, p_val))
        m_seen = _compute_regression_metrics(y_test_seen, p_seen)
        m_seen.update(_compute_price_errors(test_seen_df, p_seen))
        m_unseen = _compute_regression_metrics(y_test_unseen, p_unseen)
        m_unseen.update(_compute_price_errors(test_unseen_df, p_unseen))

        return {
            "validation": m_val,
            "test_seen_issuers": m_seen,
            "test_unseen_issuers": m_unseen,
            "fallback_count_validation": int(x_val["comparable_spread_bps"].isna().sum()),
        }
