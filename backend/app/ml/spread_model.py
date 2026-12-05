"""Module 5: ML Spread Prediction & Explainable Valuation Inference Engine."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from app.core.config import get_settings
from app.core.exceptions import ModelNotTrainedError
from app.ml.explainability import (
    CAUSALITY_DISCLAIMER,
    build_shap_explainer,
    explain_single_prediction,
)
from app.ml.features import FEATURE_SCHEMA_VERSION, build_single_feature_row
from app.models.domain import ValuationContext
from app.schemas.common import AuditMetadata, CreditRating, DiscountingMode
from app.schemas.valuation import (
    BondPricingRequest,
    ComparableSearchRequest,
    FeatureAttribution,
    SpreadDecomposition,
    ValuationPredictRequest,
    ValuationPredictResponse,
)
from app.services.market_data import YieldCurveModel
from app.valuation.comparables import ComparableBondEngine
from app.valuation.deterministic import DeterministicPricingEngine


class SpreadPredictionEngine:
    """
    Loads versioned ML pipelines and executes:
    Bond features -> Comparable peers -> Spread estimation -> Discount curve adjustment -> Deterministic pricing.
    """

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        pricing_engine: DeterministicPricingEngine | None = None,
        comparable_engine: ComparableBondEngine | None = None,
    ) -> None:
        self._explicit_model_dir = model_dir
        self._pricing_engine = pricing_engine or DeterministicPricingEngine()
        self._comparable_engine = comparable_engine or ComparableBondEngine(
            pricing_engine=self._pricing_engine
        )

        self._lock = threading.RLock()
        self._loaded_dir: Path | None = None
        self._total_pipe: Pipeline | None = None
        self._credit_pipe: Pipeline | None = None
        self._liquidity_pipe: Pipeline | None = None
        self._shap_background: np.ndarray | None = None
        self._shap_explainer: Any | None = None
        self._metadata: dict[str, Any] = {}

    def _resolve_model_dir(self) -> Path:
        if self._explicit_model_dir is not None:
            return self._explicit_model_dir

        settings = get_settings()
        registry_dir = settings.model_registry_dir
        if not registry_dir.exists():
            fallback = Path(__file__).resolve().parents[3] / settings.model_registry_dir
            if fallback.exists():
                registry_dir = fallback

        latest_file = registry_dir / "latest.json"
        if not latest_file.exists():
            raise ModelNotTrainedError(
                "No trained spread prediction model found in model registry.",
                details={"registry_dir": str(registry_dir)},
            )
        try:
            latest_payload = json.loads(latest_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelNotTrainedError(
                f"Corrupted model registry manifest at '{latest_file}'.",
                details={"error": str(exc)},
            ) from exc

        version = latest_payload.get("latest_model_version")
        if not version:
            raise ModelNotTrainedError("latest.json does not specify latest_model_version.")
        return registry_dir / str(version)

    def ensure_loaded(self) -> dict[str, Any]:
        """Load serialized model artifacts from disk safely (thread-safe, corruption-checked)."""
        with self._lock:
            model_dir = self._resolve_model_dir()
            if self._loaded_dir == model_dir and self._total_pipe is not None:
                return self._metadata

            total_path = model_dir / "total_spread_pipeline.joblib"
            meta_path = model_dir / "metadata.json"
            if not total_path.exists() or not meta_path.exists():
                raise ModelNotTrainedError(
                    f"Model artifacts incomplete at '{model_dir}'.",
                    details={"model_dir": str(model_dir)},
                )

            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ModelNotTrainedError(
                    f"Corrupted model metadata at '{meta_path}'.",
                    details={"error": str(exc)},
                ) from exc

            if metadata.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
                raise ModelNotTrainedError(
                    "Serialized model feature schema version does not match runtime schema.",
                    details={
                        "expected": FEATURE_SCHEMA_VERSION,
                        "found": metadata.get("feature_schema_version"),
                    },
                )

            try:
                total_pipe = joblib.load(total_path)
                credit_path = model_dir / "credit_spread_pipeline.joblib"
                liq_path = model_dir / "liquidity_spread_pipeline.joblib"
                bg_path = model_dir / "shap_background.joblib"

                credit_pipe = joblib.load(credit_path) if credit_path.exists() else None
                liquidity_pipe = joblib.load(liq_path) if liq_path.exists() else None
                shap_bg = joblib.load(bg_path) if bg_path.exists() else None
                shap_exp = build_shap_explainer(total_pipe, shap_bg)
            except Exception as exc:
                raise ModelNotTrainedError(
                    f"Failed to deserialize model artifacts at '{model_dir}': {type(exc).__name__}.",
                    details={"model_dir": str(model_dir), "error": str(exc)},
                ) from exc

            self._total_pipe = total_pipe
            self._credit_pipe = credit_pipe
            self._liquidity_pipe = liquidity_pipe
            self._shap_background = shap_bg
            self._shap_explainer = shap_exp
            self._metadata = metadata
            self._loaded_dir = model_dir
            return self._metadata

    def predict_spread_components(
        self,
        features_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, str]:
        """
        Predict spread vectors enforcing exact additivity when component identification holds.

        When credit and liquidity pipelines are both supported and loaded:
          credit_i = round(max(0, credit_pipe(x_i)), 4)
          liq_i    = round(max(0, liq_pipe(x_i)), 4)
          total_i  = round(credit_i + liq_i, 4)

        Otherwise returns composite total predictions with None components and explicit caveat.
        """
        metadata = self.ensure_loaded()
        assert self._total_pipe is not None

        decomp_meta = metadata.get("additive_decomposition", {})
        decomp_supported = bool(decomp_meta.get("supported", True))
        if (
            decomp_supported
            and self._credit_pipe is not None
            and self._liquidity_pipe is not None
        ):
            raw_c = np.maximum(0.0, np.asarray(self._credit_pipe.predict(features_df), dtype=np.float64))
            raw_l = np.maximum(0.0, np.asarray(self._liquidity_pipe.predict(features_df), dtype=np.float64))
            credit_arr = np.round(raw_c, 4)
            liq_arr = np.round(raw_l, 4)
            total_arr = np.round(credit_arr + liq_arr, 4)
            note = (
                "Exact additive decomposition enforced: total_spread_bps = credit_spread_bps + "
                "liquidity_spread_bps (component pipelines trained on decomposed ground-truth targets)."
            )
            return total_arr, credit_arr, liq_arr, note

        raw_tot = np.maximum(0.0, np.asarray(self._total_pipe.predict(features_df), dtype=np.float64))
        total_arr = np.round(raw_tot, 4)
        note = (
            "Separate credit vs liquidity spread identification is not statistically supported "
            "by the current training artifacts; returning composite total spread without "
            "fabricating unidentifiable components."
        )
        return total_arr, None, None, note

    def predict_point_and_components(
        self,
        row_df: pd.DataFrame,
    ) -> tuple[float, float | None, float | None, str]:
        """Predict single-row (total_spread_bps, credit_spread_bps, liquidity_spread_bps, note)."""
        total_arr, credit_arr, liq_arr, note = self.predict_spread_components(row_df)
        credit_val = float(credit_arr[0]) if credit_arr is not None else None
        liq_val = float(liq_arr[0]) if liq_arr is not None else None
        return float(total_arr[0]), credit_val, liq_val, note

    def predict_valuation(self, request: ValuationPredictRequest) -> ValuationPredictResponse:
        """Predict spread, adjust discount curve, price deterministically, and explain via SHAP."""
        metadata = self.ensure_loaded()
        assert self._total_pipe is not None

        warnings: list[str] = []
        inst = request.instrument
        curve = request.market_snapshot.benchmark_curve

        # 1. Deterministic risk-free baseline duration & benchmark yield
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

        # 2. Comparable bond retrieval (strictly point-in-time / explicit pool)
        comp_response = self._comparable_engine.search(
            ComparableSearchRequest(
                instrument=inst,
                valuation_date=request.valuation_date,
                top_k=request.top_k_comparables,
                target_modified_duration=risk_free.modified_duration,
                benchmark_curve=curve,
                candidates=request.candidates,
            )
        )
        comp_count = len(comp_response.comparables)
        comp_spread = comp_response.spread_estimate.estimated_total_spread_bps
        comp_avg_dist = (
            float(np.mean([c.distance for c in comp_response.comparables]))
            if comp_count > 0
            else None
        )
        if comp_count == 0:
            warnings.append(
                "No eligible comparable bonds found; spread predicted without peer anchor."
            )

        # 3. Explicit data quality warnings for missing optional inputs (no silent assumptions)
        if inst.credit_rating == CreditRating.UNRATED:
            warnings.append(
                "Instrument credit_rating is UNRATED; credit notch imputed during preprocessing."
            )
        if request.market_snapshot.market_volatility_index is None:
            warnings.append(
                "market_volatility_index not supplied; imputed from training median."
            )
        missing_liq = [
            name
            for name, val in (
                ("trade_count_30d", request.trade_count_30d),
                ("days_since_last_trade", request.days_since_last_trade),
                ("bid_ask_spread_bps", request.bid_ask_spread_bps),
                ("outstanding_amount", inst.outstanding_amount),
            )
            if val is None
        ]
        if missing_liq:
            warnings.append(
                f"Missing liquidity indicators ({', '.join(missing_liq)}) imputed from training medians."
            )

        # 4. Build strictly ordered feature row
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

        # 5. Predict additive spread components when supported, else composite total
        pred_total_spread, pred_credit, pred_liq, decomp_note = (
            self.predict_point_and_components(row_df)
        )

        # 6. Discount curve adjustment -> Deterministic pricing engine -> Fair value
        fair_pricing = self._pricing_engine.price(
            BondPricingRequest(
                instrument=inst,
                settlement_date=request.valuation_date,
                discount_mode=DiscountingMode.YIELD_CURVE,
                yield_curve=curve,
                spread_bps=pred_total_spread,
            )
        )
        warnings.extend(fair_pricing.warnings)

        # 7. SHAP local attributions
        factors_inc: list[FeatureAttribution] = []
        factors_dec: list[FeatureAttribution] = []
        if request.include_shap_explanations:
            _, factors_inc, factors_dec = explain_single_prediction(
                self._total_pipe,
                row_df,
                background_trans=self._shap_background,
                explainer=self._shap_explainer,
            )

        settings = get_settings()
        return ValuationPredictResponse(
            instrument_id=inst.instrument_id,
            valuation_date=request.valuation_date,
            predicted_spread_bps=pred_total_spread,
            predicted_credit_spread_bps=pred_credit,
            predicted_liquidity_spread_bps=pred_liq,
            spread_decomposition_note=decomp_note,
            estimated_clean_price=fair_pricing.clean_price,
            estimated_dirty_price=fair_pricing.dirty_price,
            estimated_ytm_pct=fair_pricing.ytm_pct,
            accrued_interest=fair_pricing.accrued_interest,
            modified_duration=fair_pricing.modified_duration,
            macaulay_duration=fair_pricing.macaulay_duration,
            convexity=fair_pricing.convexity,
            dv01=fair_pricing.dv01,
            model_version=str(metadata["model_version"]),
            feature_schema_version=str(metadata["feature_schema_version"]),
            comparable_bonds=comp_response.comparables,
            comparable_baseline_spread_bps=comp_spread,
            factors_increasing_spread=factors_inc,
            factors_decreasing_spread=factors_dec,
            shap_causality_disclaimer=CAUSALITY_DISCLAIMER,
            data_quality_warnings=list(dict.fromkeys(warnings)),
            audit=AuditMetadata(
                engine_version=settings.app_version,
                model_version=str(metadata["model_version"]),
                data_snapshot_id=request.market_snapshot.snapshot_id,
            ),
        )

    def predict_spread(
        self,
        context: ValuationContext,
    ) -> tuple[SpreadDecomposition, list[FeatureAttribution]]:
        """Contract method returning SpreadDecomposition and SHAP attributions for downstream engines."""
        pred = self.predict_valuation(
            ValuationPredictRequest(
                instrument=context.instrument,
                valuation_date=context.valuation_date,
                market_snapshot=context.market_snapshot,
            )
        )
        curve_model = YieldCurveModel(context.market_snapshot.benchmark_curve)
        ttm_years = (context.instrument.maturity_date - context.valuation_date).days / 365.0
        bench_rate, _ = curve_model.rate_at(ttm_years)

        credit = pred.predicted_credit_spread_bps or 0.0
        liq = pred.predicted_liquidity_spread_bps or 0.0
        residual = round(pred.predicted_spread_bps - (credit + liq), 4)
        decomp = SpreadDecomposition(
            benchmark_yield_pct=round(bench_rate * 100.0, 6),
            credit_spread_bps=credit,
            liquidity_spread_bps=liq,
            model_residual_bps=residual,
            total_spread_bps=pred.predicted_spread_bps,
        )
        combined = pred.factors_increasing_spread + pred.factors_decreasing_spread
        return decomp, combined
