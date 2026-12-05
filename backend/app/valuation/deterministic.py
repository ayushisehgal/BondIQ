"""Module 3: Deterministic Bond Pricing & Sensitivity Engine (QuantLib + SciPy)."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

from scipy.optimize import brentq

from app.core.config import get_settings
from app.core.exceptions import ValuationComputationError
from app.schemas.bond import BondInstrument, CashFlowSchedule
from app.schemas.common import (
    AuditMetadata,
    CompoundingFrequency,
    CurveCompounding,
    DiscountingMode,
)
from app.schemas.market import YieldCurve
from app.schemas.valuation import (
    BondPricingRequest,
    BondPricingResponse,
    BondSensitivityRequest,
    BondSensitivityResponse,
    DeterministicValuationResult,
    DiscountedCashFlowItem,
    PricingConventionMetadata,
    SensitivityScenarioResult,
)
from app.services.market_data import YieldCurveModel, compute_discount_factor
from app.valuation.cashflows import BondCashFlowEngine
from app.valuation.conventions import periods_per_year, quantize_money


class DeterministicPricingEngine:
    """Computes discounted cash flow prices, YTM, duration, convexity, DV01, and shocks."""

    def __init__(self, cashflow_engine: BondCashFlowEngine | None = None) -> None:
        self._cashflow_engine = cashflow_engine or BondCashFlowEngine()

    def price(self, request: BondPricingRequest) -> BondPricingResponse:
        """Price a bond deterministically using flat yield, continuous zero, or yield curve."""
        settlement_date = request.effective_settlement_date
        schedule = self._cashflow_engine.build_schedule(request.instrument, settlement_date)
        warnings = list(schedule.warnings)

        (
            discounted_items,
            dirty_price_float,
            macaulay_duration,
            modified_duration,
            convexity,
            compounding_used,
            solved_ytm,
        ) = self._discount_schedule(request=request, schedule=schedule, warnings=warnings)

        if dirty_price_float <= 0.0:
            raise ValuationComputationError(
                "Computed dirty price must be strictly positive.",
                details={"instrument_id": request.instrument.instrument_id},
            )

        dirty_price = quantize_money(dirty_price_float)
        accrued_interest = schedule.accrued_interest
        clean_price = dirty_price - accrued_interest

        face_value = request.instrument.face_value
        clean_price_pct_par = quantize_money((clean_price / face_value) * Decimal("100"))
        dirty_price_pct_par = quantize_money((dirty_price / face_value) * Decimal("100"))
        dv01 = modified_duration * dirty_price_float * 1e-4

        settings = get_settings()
        return BondPricingResponse(
            instrument_id=request.instrument.instrument_id,
            settlement_date=settlement_date,
            clean_price=clean_price,
            dirty_price=dirty_price,
            accrued_interest=accrued_interest,
            clean_price_pct_par=clean_price_pct_par,
            dirty_price_pct_par=dirty_price_pct_par,
            ytm_pct=solved_ytm * 100.0,
            macaulay_duration=macaulay_duration,
            modified_duration=modified_duration,
            convexity=convexity,
            dv01=dv01,
            conventions=PricingConventionMetadata(
                discount_mode=request.discount_mode,
                day_count=request.instrument.day_count,
                yield_compounding=compounding_used,
            ),
            discounted_cash_flows=discounted_items,
            warnings=self._dedupe_warnings(warnings),
            audit=AuditMetadata(
                engine_version=settings.app_version,
                data_snapshot_id=request.yield_curve.curve_id if request.yield_curve else None,
            ),
        )

    def price_risk_free(
        self,
        instrument: BondInstrument,
        valuation_date: date,
        benchmark_curve: YieldCurve,
    ) -> DeterministicValuationResult:
        """Discount contractual cash flows along a benchmark curve for downstream valuation."""
        pricing = self.price(
            BondPricingRequest(
                instrument=instrument,
                settlement_date=valuation_date,
                discount_mode=DiscountingMode.YIELD_CURVE,
                yield_curve=benchmark_curve,
                spread_bps=0.0,
            )
        )
        return DeterministicValuationResult(
            risk_free_clean_price=pricing.clean_price,
            risk_free_dirty_price=pricing.dirty_price,
            accrued_interest=pricing.accrued_interest,
            modified_duration=pricing.modified_duration,
            macaulay_duration=pricing.macaulay_duration,
            convexity=pricing.convexity,
            dv01=pricing.dv01,
        )

    def analyze_sensitivity(self, request: BondSensitivityRequest) -> BondSensitivityResponse:
        """Compare full repricing against duration and duration+convexity approximations."""
        base_request = request.pricing_request
        base_price = self.price(base_request)
        base_dirty_float = float(base_price.dirty_price)

        scenarios: list[SensitivityScenarioResult] = []
        all_warnings = list(base_price.warnings)

        for shock_bps in request.shock_bps_list:
            shocked_req = base_request.model_copy(
                update={"spread_bps": base_request.spread_bps + shock_bps}
            )
            shocked_price = self.price(shocked_req)
            all_warnings.extend(shocked_price.warnings)

            actual_change = shocked_price.dirty_price - base_price.dirty_price
            actual_pct = (float(actual_change) / base_dirty_float) * 100.0

            dy = shock_bps / 10_000.0
            dur_change_float = -base_price.modified_duration * base_dirty_float * dy
            dur_conv_change_float = (
                -base_price.modified_duration * dy + 0.5 * base_price.convexity * (dy**2)
            ) * base_dirty_float

            dur_change = quantize_money(dur_change_float)
            dur_conv_change = quantize_money(dur_conv_change_float)

            scenarios.append(
                SensitivityScenarioResult(
                    shock_bps=shock_bps,
                    repriced_clean_price=shocked_price.clean_price,
                    repriced_dirty_price=shocked_price.dirty_price,
                    actual_price_change=actual_change,
                    actual_pct_change=actual_pct,
                    duration_estimated_change=dur_change,
                    duration_convexity_estimated_change=dur_conv_change,
                    duration_approximation_error=actual_change - dur_change,
                    duration_convexity_error=actual_change - dur_conv_change,
                )
            )

        settings = get_settings()
        return BondSensitivityResponse(
            instrument_id=base_price.instrument_id,
            settlement_date=base_price.settlement_date,
            base_clean_price=base_price.clean_price,
            base_dirty_price=base_price.dirty_price,
            base_ytm_pct=base_price.ytm_pct,
            macaulay_duration=base_price.macaulay_duration,
            modified_duration=base_price.modified_duration,
            convexity=base_price.convexity,
            dv01=base_price.dv01,
            scenarios=scenarios,
            warnings=self._dedupe_warnings(all_warnings),
            audit=AuditMetadata(
                engine_version=settings.app_version,
                data_snapshot_id=base_request.yield_curve.curve_id if base_request.yield_curve else None,
            ),
        )

    def solve_ytm(
        self,
        schedule: CashFlowSchedule,
        target_dirty_price: float,
        compounding: CompoundingFrequency | CurveCompounding,
    ) -> float:
        """Solve for the constant yield y that matches target_dirty_price via Brent's method."""
        if target_dirty_price <= 0.0:
            raise ValuationComputationError("Target dirty price must be positive to solve YTM.")

        cfs = [(float(cf.total_amount), cf.time_to_payment_years) for cf in schedule.cash_flows]
        periods = periods_per_year(compounding)

        def pv_error(y: float) -> float:
            if compounding == CurveCompounding.CONTINUOUS or periods is None:
                pv = sum(amt * math.exp(-y * t) for amt, t in cfs)
            else:
                if 1.0 + y / periods <= 0.0:
                    return float("inf")
                pv = sum(amt * ((1.0 + y / periods) ** (-periods * t)) for amt, t in cfs)
            return pv - target_dirty_price

        lower = -0.49 if periods is None else max(-0.49, -periods + 1e-4)
        upper = 10.0

        f_low = pv_error(lower)
        f_high = pv_error(upper)
        if f_low * f_high > 0.0:
            raise ValuationComputationError(
                "Could not bracket YTM root for the provided price and cash flows.",
                details={"target_dirty_price": target_dirty_price},
            )

        return float(brentq(pv_error, lower, upper, xtol=1e-12, rtol=1e-12, maxiter=200))

    def _discount_schedule(
        self,
        *,
        request: BondPricingRequest,
        schedule: CashFlowSchedule,
        warnings: list[str],
    ) -> tuple[
        list[DiscountedCashFlowItem],
        float,
        float,
        float,
        float,
        CompoundingFrequency | CurveCompounding,
        float,
    ]:
        spread_dec = request.spread_bps / 10_000.0
        discounted_items: list[DiscountedCashFlowItem] = []

        dirty_price_float = 0.0
        weighted_time = 0.0
        weighted_mod_time = 0.0
        weighted_conv = 0.0

        if request.discount_mode == DiscountingMode.FLAT_YIELD:
            assert request.flat_yield is not None
            compounding_used = self._resolve_flat_compounding(request)
            periods = periods_per_year(compounding_used)
            assert periods is not None
            eff_yield = request.flat_yield + spread_dec

            for cf in schedule.cash_flows:
                t = cf.time_to_payment_years
                try:
                    df = compute_discount_factor(
                        rate=eff_yield,
                        tenor_years=t,
                        compounding=compounding_used,
                        periods=periods,
                    )
                except ValueError as exc:
                    raise ValuationComputationError(
                        str(exc),
                        details={"effective_yield": eff_yield, "periods": periods, "tenor_years": t},
                    ) from exc
                amt = float(cf.total_amount)
                pv = amt * df
                dirty_price_float += pv
                weighted_time += t * pv
                weighted_mod_time += (t / (1.0 + eff_yield / periods)) * pv
                weighted_conv += ((t * (t + 1.0 / periods)) / ((1.0 + eff_yield / periods) ** 2)) * pv

                discounted_items.append(
                    DiscountedCashFlowItem(
                        cash_flow=cf,
                        discount_rate=eff_yield,
                        discount_factor=df,
                        present_value=quantize_money(pv),
                    )
                )

            if dirty_price_float <= 0.0:
                raise ValuationComputationError(
                    "Discounted dirty price must remain strictly positive.",
                    details={"dirty_price": dirty_price_float},
                )
            macaulay = weighted_time / dirty_price_float
            modified = weighted_mod_time / dirty_price_float
            convexity = weighted_conv / dirty_price_float
            return (
                discounted_items,
                dirty_price_float,
                macaulay,
                modified,
                convexity,
                compounding_used,
                eff_yield,
            )

        if request.discount_mode == DiscountingMode.CONTINUOUS_ZERO:
            assert request.flat_yield is not None
            eff_rate = request.flat_yield + spread_dec
            compounding_used = CurveCompounding.CONTINUOUS

            for cf in schedule.cash_flows:
                t = cf.time_to_payment_years
                df = math.exp(-eff_rate * t)
                amt = float(cf.total_amount)
                pv = amt * df
                dirty_price_float += pv
                weighted_time += t * pv
                weighted_conv += (t**2) * pv

                discounted_items.append(
                    DiscountedCashFlowItem(
                        cash_flow=cf,
                        discount_rate=eff_rate,
                        discount_factor=df,
                        present_value=quantize_money(pv),
                    )
                )

            macaulay = weighted_time / dirty_price_float
            modified = macaulay
            convexity = weighted_conv / dirty_price_float
            return (
                discounted_items,
                dirty_price_float,
                macaulay,
                modified,
                convexity,
                compounding_used,
                eff_rate,
            )

        # YIELD_CURVE mode
        assert request.yield_curve is not None
        curve_model = YieldCurveModel(request.yield_curve)
        curve_comp = request.yield_curve.compounding
        curve_periods = periods_per_year(curve_comp)

        for cf in schedule.cash_flows:
            t = cf.time_to_payment_years
            try:
                df, eff_rate, warn = curve_model.discount_factor(
                    t, spread_bps=request.spread_bps
                )
            except ValueError as exc:
                raise ValuationComputationError(
                    str(exc),
                    details={"tenor_years": t, "spread_bps": request.spread_bps},
                ) from exc
            if warn:
                warnings.append(warn)

            amt = float(cf.total_amount)
            pv = amt * df
            dirty_price_float += pv
            weighted_time += t * pv

            if curve_comp == CurveCompounding.CONTINUOUS or curve_periods is None:
                weighted_mod_time += t * pv
                weighted_conv += (t**2) * pv
            else:
                weighted_mod_time += (t / (1.0 + eff_rate / curve_periods)) * pv
                weighted_conv += (
                    (t * (t + 1.0 / curve_periods)) / ((1.0 + eff_rate / curve_periods) ** 2)
                ) * pv

            discounted_items.append(
                DiscountedCashFlowItem(
                    cash_flow=cf,
                    discount_rate=eff_rate,
                    discount_factor=df,
                    present_value=quantize_money(pv),
                )
            )

        if dirty_price_float <= 0.0:
            raise ValuationComputationError(
                "Discounted dirty price must remain strictly positive.",
                details={"dirty_price": dirty_price_float},
            )
        macaulay = weighted_time / dirty_price_float
        modified = weighted_mod_time / dirty_price_float
        convexity = weighted_conv / dirty_price_float

        ytm_compounding = self._resolve_ytm_compounding_for_curve(request.instrument)
        solved_ytm = self.solve_ytm(schedule, dirty_price_float, ytm_compounding)
        return (
            discounted_items,
            dirty_price_float,
            macaulay,
            modified,
            convexity,
            curve_comp,
            solved_ytm,
        )

    @staticmethod
    def _resolve_flat_compounding(request: BondPricingRequest) -> CompoundingFrequency:
        if request.yield_compounding is not None:
            if request.yield_compounding == CompoundingFrequency.ZERO:
                return CompoundingFrequency.ANNUAL
            return request.yield_compounding
        if request.instrument.frequency == CompoundingFrequency.ZERO:
            return CompoundingFrequency.ANNUAL
        return request.instrument.frequency

    @staticmethod
    def _resolve_ytm_compounding_for_curve(instrument: BondInstrument) -> CompoundingFrequency:
        if instrument.frequency == CompoundingFrequency.ZERO:
            return CompoundingFrequency.ANNUAL
        return instrument.frequency

    @staticmethod
    def _dedupe_warnings(warnings: list[str]) -> list[str]:
        return list(dict.fromkeys(warnings))
