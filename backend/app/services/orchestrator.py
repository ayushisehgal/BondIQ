"""End-to-end 14-step BondIQ Valuation Orchestrator with batch vectorization and profiling."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import CurveExtrapolationError, InvalidInstrumentError
from app.core.logging import request_id_ctx
from app.ml.explainability import CAUSALITY_DISCLAIMER, explain_single_prediction
from app.ml.features import FEATURE_SCHEMA_VERSION, build_single_feature_row
from app.ml.spread_model import SpreadPredictionEngine
from app.monitoring.drift import ModelMonitoringEngine
from app.monitoring.risk_validation import RiskValidationEngine
from app.schemas.common import CouponType, CreditRating, DiscountingMode
from app.schemas.valuation import (
    BatchValuationRequest,
    BatchValuationResponse,
    BondPricingRequest,
    BootstrapUncertaintyDiagnostics,
    CalibratedIntervalLevel,
    ComparableSearchRequest,
    OrchestratedExplainability,
    OrchestratedValuationReport,
    ValuationPredictRequest,
)
from app.services.audit import AuditPersistenceService
from app.services.market_data import YieldCurveModel
from app.uncertainty.calibrator import (
    UncertaintyCalibrationEngine,
    finite_sample_conformal_quantile,
)
from app.valuation.cashflows import BondCashFlowEngine
from app.valuation.comparables import ComparableBondEngine
from app.valuation.deterministic import DeterministicPricingEngine


def _hash_request_snapshot(request: ValuationPredictRequest) -> str:
    canonical = json.dumps(request.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ValuationOrchestrator:
    """Coordinates all 14 BondIQ valuation, uncertainty, explainability, and audit stages."""

    def __init__(
        self,
        *,
        cashflow_engine: BondCashFlowEngine | None = None,
        pricing_engine: DeterministicPricingEngine | None = None,
        comparable_engine: ComparableBondEngine | None = None,
        spread_engine: SpreadPredictionEngine | None = None,
        uncertainty_engine: UncertaintyCalibrationEngine | None = None,
        monitoring_engine: ModelMonitoringEngine | None = None,
        risk_engine: RiskValidationEngine | None = None,
        audit_service: AuditPersistenceService | None = None,
    ) -> None:
        self.cashflow_engine = cashflow_engine or BondCashFlowEngine()
        self.pricing_engine = pricing_engine or DeterministicPricingEngine(
            cashflow_engine=self.cashflow_engine
        )
        self.comparable_engine = comparable_engine or ComparableBondEngine(
            pricing_engine=self.pricing_engine
        )
        self.spread_engine = spread_engine or SpreadPredictionEngine(
            pricing_engine=self.pricing_engine,
            comparable_engine=self.comparable_engine,
        )
        self.monitoring_engine = monitoring_engine or ModelMonitoringEngine()
        self.risk_engine = risk_engine or RiskValidationEngine()
        self.uncertainty_engine = uncertainty_engine or UncertaintyCalibrationEngine(
            spread_engine=self.spread_engine,
            pricing_engine=self.pricing_engine,
            comparable_engine=self.comparable_engine,
            monitoring_engine=self.monitoring_engine,
            risk_engine=self.risk_engine,
        )
        self.audit_service = audit_service or AuditPersistenceService()

    def execute(
        self,
        request: ValuationPredictRequest,
        *,
        db: Session | None = None,
        request_id_override: str | None = None,
    ) -> OrchestratedValuationReport:
        """Execute the complete 14-step illiquid bond valuation workflow."""
        settings = get_settings()
        timings: dict[str, float] = {}
        warnings: list[str] = []

        valuation_id = str(uuid4())
        req_id = request_id_override or request_id_ctx.get() or str(uuid4())
        valuation_ts = datetime.now(timezone.utc)
        snapshot_hash = _hash_request_snapshot(request)

        # Ensure ML + uncertainty artifacts are loaded and inspected upfront
        t0 = time.perf_counter()
        ml_meta, unc_meta = self.uncertainty_engine._ensure_loaded()
        timings["artifact_load_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        assert self.spread_engine._total_pipe is not None
        assert self.uncertainty_engine._cal_residuals is not None
        assert self.uncertainty_engine._ood_profile is not None

        inst = request.instrument
        curve = request.market_snapshot.benchmark_curve
        calibration_stats = self._extract_calibration_summary(unc_meta)
        market_data_version = f"{request.market_snapshot.snapshot_id}:{curve.curve_id}@v{curve.version}"

        # Step 1 & 2: Validate bond info & market data freshness (including look-ahead bias check)
        t1 = time.perf_counter()
        mkt_age_days = (request.valuation_date - request.market_snapshot.as_of_timestamp.date()).days
        if mkt_age_days > 3:
            warnings.append(
                f"Market snapshot timestamp lags valuation_date by {mkt_age_days} days."
            )
        if inst.credit_rating == CreditRating.UNRATED:
            warnings.append("Instrument credit_rating is UNRATED; notch imputed during preprocessing.")
        if request.market_snapshot.market_volatility_index is None:
            warnings.append("market_volatility_index missing; imputed from training median.")

        early_abstentions: list[str] = []
        if mkt_age_days < 0:
            lookahead_msg = (
                f"Look-ahead bias violation: market_snapshot.as_of_timestamp "
                f"({request.market_snapshot.as_of_timestamp.date().isoformat()}) post-dates "
                f"valuation_date ({request.valuation_date.isoformat()})."
            )
            warnings.append(lookahead_msg)
            early_abstentions.append(lookahead_msg)
        if inst.coupon_type not in (CouponType.FIXED, CouponType.ZERO_COUPON):
            early_abstentions.append(
                f"Unsupported coupon_type '{inst.coupon_type}' for deterministic DCF valuation."
            )
        if inst.is_callable or inst.is_putable:
            early_abstentions.append(
                "Embedded call/put optionality is not supported by the non-callable DCF engine."
            )
        timings["validation_ms"] = round((time.perf_counter() - t1) * 1000.0, 3)

        if early_abstentions:
            report = self._build_abstained_report(
                valuation_id=valuation_id,
                request_id=req_id,
                request=request,
                valuation_ts=valuation_ts,
                snapshot_hash=snapshot_hash,
                market_data_version=market_data_version,
                ml_meta=ml_meta,
                unc_meta=unc_meta,
                calibration_stats=calibration_stats,
                abstention_reasons=early_abstentions,
                warnings=warnings,
                timings=timings,
                engine_version=settings.app_version,
            )
            return self._maybe_persist(report, request=request, ml_meta=ml_meta, db=db)

        # Step 3 & 4: Generate contractual cash flows & validate benchmark yield curve
        t2 = time.perf_counter()
        try:
            schedule = self.cashflow_engine.build_schedule(inst, request.valuation_date)
            warnings.extend(schedule.warnings)

            risk_free = self.pricing_engine.price(
                BondPricingRequest(
                    instrument=inst,
                    settlement_date=request.valuation_date,
                    discount_mode=DiscountingMode.YIELD_CURVE,
                    yield_curve=curve,
                    spread_bps=0.0,
                )
            )
            ttm_years = (inst.maturity_date - request.valuation_date).days / 365.0
            curve_model = YieldCurveModel(curve)
            bench_rate, bench_warn = curve_model.rate_at(ttm_years)
            if bench_warn:
                warnings.append(bench_warn)
        except (CurveExtrapolationError, InvalidInstrumentError) as exc:
            timings["cashflow_and_curve_ms"] = round((time.perf_counter() - t2) * 1000.0, 3)
            reason = f"Critical market/instrument limitation: {exc.message}"
            report = self._build_abstained_report(
                valuation_id=valuation_id,
                request_id=req_id,
                request=request,
                valuation_ts=valuation_ts,
                snapshot_hash=snapshot_hash,
                market_data_version=market_data_version,
                ml_meta=ml_meta,
                unc_meta=unc_meta,
                calibration_stats=calibration_stats,
                abstention_reasons=[reason],
                warnings=warnings + [reason],
                timings=timings,
                engine_version=settings.app_version,
            )
            return self._maybe_persist(report, request=request, ml_meta=ml_meta, db=db)
        timings["cashflow_and_curve_ms"] = round((time.perf_counter() - t2) * 1000.0, 3)

        # Step 5: Identify eligible comparable bonds
        t3 = time.perf_counter()
        comp_resp = self.comparable_engine.search(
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
        if comp_count == 0:
            warnings.append("No eligible comparable peers available.")
        timings["comparables_ms"] = round((time.perf_counter() - t3) * 1000.0, 3)

        # Step 6 & 7: Feature vector, credit/liquidity/total ML spread inference & SHAP
        t4 = time.perf_counter()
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
        point_spread_bps, pred_credit, pred_liq, decomp_note = (
            self.spread_engine.predict_point_and_components(row_df)
        )

        explainability: OrchestratedExplainability | None = None
        if request.include_shap_explanations:
            _, inc, dec = explain_single_prediction(
                self.spread_engine._total_pipe,
                row_df,
                background_trans=self.spread_engine._shap_background,
                explainer=self.spread_engine._shap_explainer,
            )
            explainability = OrchestratedExplainability(
                factors_increasing_spread=inc,
                factors_decreasing_spread=dec,
                shap_causality_disclaimer=CAUSALITY_DISCLAIMER,
            )
        timings["ml_and_shap_ms"] = round((time.perf_counter() - t4) * 1000.0, 3)

        # Step 9, 11, 12: Bootstrap epistemic variance, OOD checks & reliability/abstention policy
        t5 = time.perf_counter()
        boot_preds = np.array(
            [max(0.0, float(m.predict(row_df)[0])) for m in self.uncertainty_engine._bootstrap_models],
            dtype=np.float64,
        )
        boot_std = round(float(np.std(boot_preds, ddof=1)) if len(boot_preds) > 1 else 0.0, 4)
        bootstrap_diag = BootstrapUncertaintyDiagnostics(
            ensemble_size=len(self.uncertainty_engine._bootstrap_models),
            ensemble_mean_spread_bps=round(float(np.mean(boot_preds)), 4),
            ensemble_std_spread_bps=boot_std,
            quantiles_bps={
                f"q{int(q * 100):02d}": round(float(np.quantile(boot_preds, q)), 4)
                for q in (0.05, 0.25, 0.50, 0.75, 0.95)
            },
        )
        q90, _, _, cal_sufficient, cal_warn = self.uncertainty_engine.resolve_quantile_for_request(
            request, 0.90
        )
        ood_assessment, abstained, abstention_reasons = (
            self.monitoring_engine.assess_ood_and_reliability(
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
                min_comparable_distance=comp_resp.report.min_peer_distance,
                ensemble_std_bps=boot_std,
                conformal_90_half_width_bps=q90,
                profile=self.uncertainty_engine._ood_profile,
                calibration_sample_sufficient=cal_sufficient,
                calibration_stratum_warning=cal_warn,
            )
        )
        warnings.extend(ood_assessment.warnings)
        timings["uncertainty_and_ood_ms"] = round((time.perf_counter() - t5) * 1000.0, 3)

        if abstained:
            report = OrchestratedValuationReport(
                valuation_id=valuation_id,
                request_id=req_id,
                instrument=inst,
                valuation_date=request.valuation_date,
                valuation_timestamp=valuation_ts,
                market_data_timestamp=request.market_snapshot.as_of_timestamp,
                abstained=True,
                abstention_reasons=abstention_reasons,
                reliability_status="ABSTAIN",
                spread_decomposition_note=(
                    "Valuation abstained under reliability policy; no spread or fair price emitted."
                ),
                bootstrap_uncertainty=bootstrap_diag,
                comparable_bonds=comp_resp.comparables,
                comparable_baseline_spread_bps=comp_spread,
                calibration_statistics=calibration_stats,
                ood_assessment=ood_assessment,
                explainability=explainability,
                data_quality_warnings=list(dict.fromkeys(warnings)),
                model_version=str(ml_meta["model_version"]),
                feature_schema_version=str(ml_meta["feature_schema_version"]),
                calibrator_version=str(unc_meta["calibration_version"]),
                engine_version=settings.app_version,
                market_data_version=market_data_version,
                input_snapshot_sha256=snapshot_hash,
                step_timings_ms=timings,
            )
            return self._maybe_persist(report, request=request, ml_meta=ml_meta, db=db)

        # Step 8 & 10: Deterministic fair value + 80%, 90%, 95% conformal price/yield intervals
        t6 = time.perf_counter()
        fair_pricing = self.pricing_engine.price(
            BondPricingRequest(
                instrument=inst,
                settlement_date=request.valuation_date,
                discount_mode=DiscountingMode.YIELD_CURVE,
                yield_curve=curve,
                spread_bps=point_spread_bps,
            )
        )
        warnings.extend(fair_pricing.warnings)

        intervals = self._build_conformal_intervals(
            request=request,
            point_spread_bps=point_spread_bps,
            point_pricing=fair_pricing,
            cal_residuals=self.uncertainty_engine._cal_residuals,
        )
        risk_warnings = self.risk_engine.validate_price_and_intervals(
            pricing=fair_pricing, intervals=intervals
        )
        warnings.extend(risk_warnings)
        timings["pricing_and_intervals_ms"] = round((time.perf_counter() - t6) * 1000.0, 3)

        # Step 13 & 14: Build final report and persist
        report = OrchestratedValuationReport(
            valuation_id=valuation_id,
            request_id=req_id,
            instrument=inst,
            valuation_date=request.valuation_date,
            valuation_timestamp=valuation_ts,
            market_data_timestamp=request.market_snapshot.as_of_timestamp,
            abstained=False,
            abstention_reasons=[],
            reliability_status=ood_assessment.reliability_status,
            clean_price=fair_pricing.clean_price,
            dirty_price=fair_pricing.dirty_price,
            accrued_interest=fair_pricing.accrued_interest,
            ytm_pct=fair_pricing.ytm_pct,
            modified_duration=fair_pricing.modified_duration,
            macaulay_duration=fair_pricing.macaulay_duration,
            convexity=fair_pricing.convexity,
            dv01=fair_pricing.dv01,
            point_spread_bps=point_spread_bps,
            credit_spread_bps=pred_credit,
            liquidity_spread_bps=pred_liq,
            spread_decomposition_note=decomp_note,
            prediction_intervals=intervals,
            bootstrap_uncertainty=bootstrap_diag,
            comparable_bonds=comp_resp.comparables,
            comparable_baseline_spread_bps=comp_spread,
            calibration_statistics=calibration_stats,
            ood_assessment=ood_assessment,
            explainability=explainability,
            data_quality_warnings=list(dict.fromkeys(warnings)),
            model_version=str(ml_meta["model_version"]),
            feature_schema_version=str(ml_meta["feature_schema_version"]),
            calibrator_version=str(unc_meta["calibration_version"]),
            engine_version=settings.app_version,
            market_data_version=market_data_version,
            input_snapshot_sha256=snapshot_hash,
            step_timings_ms=timings,
        )
        return self._maybe_persist(report, request=request, ml_meta=ml_meta, db=db)

    def execute_batch(
        self,
        batch_request: BatchValuationRequest,
        *,
        db: Session | None = None,
    ) -> BatchValuationResponse:
        """Vectorized batch valuation across multiple bond requests."""
        start = time.perf_counter()
        self.uncertainty_engine._ensure_loaded()

        reports: list[OrchestratedValuationReport] = []
        # Assign each batch item an isolated sub-request UUID so DB persistence never collides on PK.
        for item in batch_request.items:
            reports.append(self.execute(item, db=db, request_id_override=str(uuid4())))

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        abstained_count = sum(1 for r in reports if r.abstained)
        return BatchValuationResponse(
            total_items=len(reports),
            succeeded_count=len(reports) - abstained_count,
            abstained_count=abstained_count,
            total_duration_ms=elapsed_ms,
            reports=reports,
        )

    def _build_conformal_intervals(
        self,
        *,
        request: ValuationPredictRequest,
        point_spread_bps: float,
        point_pricing: Any,
        cal_residuals: np.ndarray,
    ) -> list[CalibratedIntervalLevel]:
        levels = sorted(set(request.confidence_levels) | {0.80, 0.90, 0.95})
        curve = request.market_snapshot.benchmark_curve
        inst = request.instrument
        intervals: list[CalibratedIntervalLevel] = []
        for lvl in levels:
            q_val, n_stratum, stratum_lbl, suff, _ = (
                self.uncertainty_engine.resolve_quantile_for_request(request, lvl)
            )
            low_spread = max(0.0, round(point_spread_bps - q_val, 4))
            high_spread = round(point_spread_bps + q_val, 4)

            low_price_res = self.pricing_engine.price(
                BondPricingRequest(
                    instrument=inst,
                    settlement_date=request.valuation_date,
                    discount_mode=DiscountingMode.YIELD_CURVE,
                    yield_curve=curve,
                    spread_bps=high_spread,
                )
            )
            high_price_res = self.pricing_engine.price(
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
        return intervals

    def _maybe_persist(
        self,
        report: OrchestratedValuationReport,
        *,
        request: ValuationPredictRequest,
        ml_meta: dict[str, Any],
        db: Session | None,
    ) -> OrchestratedValuationReport:
        if db is None:
            return report

        t_db = time.perf_counter()
        self.audit_service.persist_orchestrated_valuation(
            db=db,
            request=request,
            report=report,
            model_metadata=ml_meta,
            model_artifact_path=str(self.spread_engine._resolve_model_dir()),
        )
        timings = dict(report.step_timings_ms)
        timings["persistence_ms"] = round((time.perf_counter() - t_db) * 1000.0, 3)
        return report.model_copy(
            update={
                "persisted": True,
                "persistence_status": f"persisted:{db.bind.dialect.name if db.bind else 'sql'}",
                "step_timings_ms": timings,
            }
        )

    @staticmethod
    def _extract_calibration_summary(unc_meta: dict[str, Any]) -> dict[str, Any]:
        regimes = unc_meta.get("regimes", {})
        summary: dict[str, Any] = {
            "calibration_version": unc_meta.get("calibration_version"),
            "calibration_sample_size": unc_meta.get("calibration_sample_size"),
            "conformal_quantiles_bps": unc_meta.get("conformal_quantiles_bps"),
            "exchangeability_caveat": unc_meta.get("exchangeability_caveat"),
            "regime_90pct_summary": {},
        }
        for r_name, r_data in regimes.items():
            lvl90 = r_data.get("levels", {}).get("90%", {})
            summary["regime_90pct_summary"][r_name] = {
                "sample_count": r_data.get("sample_count"),
                "mae_bps": r_data.get("mae_bps"),
                "empirical_coverage": lvl90.get("empirical_coverage"),
                "coverage_error": lvl90.get("coverage_error"),
                "avg_interval_width_bps": lvl90.get("avg_interval_width_bps"),
                "interval_score": lvl90.get("interval_score"),
            }
        return summary

    def _build_abstained_report(
        self,
        *,
        valuation_id: str,
        request_id: str,
        request: ValuationPredictRequest,
        valuation_ts: datetime,
        snapshot_hash: str,
        market_data_version: str,
        ml_meta: dict[str, Any],
        unc_meta: dict[str, Any],
        calibration_stats: dict[str, Any],
        abstention_reasons: list[str],
        warnings: list[str],
        timings: dict[str, float],
        engine_version: str,
    ) -> OrchestratedValuationReport:
        ood_profile = self.uncertainty_engine._ood_profile
        assert ood_profile is not None
        inst = request.instrument
        ood = self.uncertainty_engine._build_abstained_response(
            request=request,
            abstention_reasons=abstention_reasons,
            ood_profile=ood_profile,
            ml_meta=ml_meta,
            unc_meta=unc_meta,
            comparable_count=0,
            min_comparable_distance=None,
            bootstrap_diag=None,
            warnings=warnings,
            settings_version=engine_version,
        ).ood_assessment

        return OrchestratedValuationReport(
            valuation_id=valuation_id,
            request_id=request_id,
            instrument=inst,
            valuation_date=request.valuation_date,
            valuation_timestamp=valuation_ts,
            market_data_timestamp=request.market_snapshot.as_of_timestamp,
            abstained=True,
            abstention_reasons=abstention_reasons,
            reliability_status="ABSTAIN",
            spread_decomposition_note="Valuation abstained under structural or market limitations.",
            calibration_statistics=calibration_stats,
            ood_assessment=ood,
            data_quality_warnings=list(dict.fromkeys(warnings)),
            model_version=str(ml_meta["model_version"]),
            feature_schema_version=str(ml_meta["feature_schema_version"]),
            calibrator_version=str(unc_meta["calibration_version"]),
            engine_version=engine_version,
            market_data_version=market_data_version,
            input_snapshot_sha256=snapshot_hash,
            step_timings_ms=timings,
        )
