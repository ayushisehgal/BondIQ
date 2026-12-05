"""Valuation, deterministic pricing, sensitivity, spread, uncertainty, and OOD schemas."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.bond import BondInstrument, CashFlowItem
from app.schemas.common import (
    AuditMetadata,
    CompoundingFrequency,
    CurveCompounding,
    DayCountConvention,
    DiscountingMode,
)
from app.schemas.market import MarketSnapshot, YieldCurve


class BondCashFlowRequest(BaseModel):
    """Input payload for generating contractual bond cash flows."""

    model_config = ConfigDict(frozen=True)

    instrument: BondInstrument
    settlement_date: date | None = None

    @model_validator(mode="after")
    def validate_settlement(self) -> BondCashFlowRequest:
        effective = self.settlement_date or self.instrument.settlement_date
        if effective is None:
            raise ValueError("settlement_date must be provided on request or instrument")
        if effective < self.instrument.issue_date:
            raise ValueError("settlement_date cannot precede instrument issue_date")
        if effective >= self.instrument.maturity_date:
            raise ValueError("settlement_date must be strictly before instrument maturity_date")
        return self

    @property
    def effective_settlement_date(self) -> date:
        assert self.settlement_date is not None or self.instrument.settlement_date is not None
        return self.settlement_date or self.instrument.settlement_date  # type: ignore[return-value]


class BondPricingRequest(BaseModel):
    """Input payload for deterministic discounted cash flow bond pricing."""

    model_config = ConfigDict(frozen=True)

    instrument: BondInstrument
    settlement_date: date | None = None
    discount_mode: DiscountingMode = DiscountingMode.FLAT_YIELD
    flat_yield: float | None = Field(
        default=None,
        ge=-0.05,
        le=1.0,
        description="Annualized decimal yield used for FLAT_YIELD or CONTINUOUS_ZERO modes",
    )
    yield_compounding: CompoundingFrequency | None = Field(
        default=None,
        description="Compounding frequency for FLAT_YIELD; defaults to instrument coupon frequency",
    )
    yield_curve: YieldCurve | None = None
    spread_bps: float = Field(
        default=0.0,
        ge=-1000.0,
        le=10000.0,
        description="Parallel spread added on top of base yield/curve in basis points",
    )

    @model_validator(mode="after")
    def validate_pricing_inputs(self) -> BondPricingRequest:
        effective = self.settlement_date or self.instrument.settlement_date
        if effective is None:
            raise ValueError("settlement_date must be provided on request or instrument")
        if effective < self.instrument.issue_date:
            raise ValueError("settlement_date cannot precede instrument issue_date")
        if effective >= self.instrument.maturity_date:
            raise ValueError("settlement_date must be strictly before instrument maturity_date")

        if self.discount_mode in (DiscountingMode.FLAT_YIELD, DiscountingMode.CONTINUOUS_ZERO):
            if self.flat_yield is None:
                raise ValueError(f"flat_yield is required when discount_mode is {self.discount_mode}")
        elif self.discount_mode == DiscountingMode.YIELD_CURVE:
            if self.yield_curve is None:
                raise ValueError("yield_curve is required when discount_mode is YIELD_CURVE")
            if self.yield_curve.currency != self.instrument.currency:
                raise ValueError(
                    f"yield_curve currency ({self.yield_curve.currency}) must match instrument currency ({self.instrument.currency})"
                )
        return self

    @property
    def effective_settlement_date(self) -> date:
        assert self.settlement_date is not None or self.instrument.settlement_date is not None
        return self.settlement_date or self.instrument.settlement_date  # type: ignore[return-value]


class DiscountedCashFlowItem(BaseModel):
    """Contractual cash flow enriched with discount factor and present value."""

    model_config = ConfigDict(frozen=True)

    cash_flow: CashFlowItem
    discount_rate: float
    discount_factor: float = Field(..., gt=0.0)
    present_value: Decimal = Field(..., ge=Decimal("0"))


class PricingConventionMetadata(BaseModel):
    """Explicit documentation of compounding, day-count, and rounding conventions used."""

    model_config = ConfigDict(frozen=True)

    discount_mode: DiscountingMode
    day_count: DayCountConvention
    yield_compounding: CompoundingFrequency | CurveCompounding
    settlement_rounding_precision: str = "0.0001"
    numeric_engine: str = "QuantLib + SciPy float64 internal; Decimal settlement rounding"


class BondPricingResponse(BaseModel):
    """Complete deterministic fixed-income valuation output."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    clean_price_pct_par: Decimal
    dirty_price_pct_par: Decimal
    ytm_pct: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    conventions: PricingConventionMetadata
    discounted_cash_flows: list[DiscountedCashFlowItem]
    warnings: list[str] = Field(default_factory=list)
    audit: AuditMetadata


class BondSensitivityRequest(BaseModel):
    """Input payload for parallel rate shock and duration-approximation comparison."""

    model_config = ConfigDict(frozen=True)

    pricing_request: BondPricingRequest
    shock_bps_list: list[float] = Field(
        default_factory=lambda: [-50.0, -25.0, 25.0, 50.0],
        min_length=1,
    )


class SensitivityScenarioResult(BaseModel):
    """Comparison of full repricing versus duration and duration+convexity approximations."""

    model_config = ConfigDict(frozen=True)

    shock_bps: float
    repriced_clean_price: Decimal
    repriced_dirty_price: Decimal
    actual_price_change: Decimal
    actual_pct_change: float
    duration_estimated_change: Decimal
    duration_convexity_estimated_change: Decimal
    duration_approximation_error: Decimal
    duration_convexity_error: Decimal


class BondSensitivityResponse(BaseModel):
    """Deterministic interest-rate shock analysis response."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    settlement_date: date
    base_clean_price: Decimal
    base_dirty_price: Decimal
    base_ytm_pct: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    scenarios: list[SensitivityScenarioResult]
    warnings: list[str] = Field(default_factory=list)
    audit: AuditMetadata


class ValuationPredictRequest(BaseModel):
    """Input payload for ML spread inference and deterministic fair-value pricing."""

    model_config = ConfigDict(frozen=True)

    instrument: BondInstrument
    valuation_date: date
    market_snapshot: MarketSnapshot
    trade_count_30d: int | None = Field(default=None, ge=0)
    days_since_last_trade: int | None = Field(default=None, ge=0)
    bid_ask_spread_bps: float | None = Field(default=None, ge=0.0)
    is_stale_observation: bool | None = None
    top_k_comparables: int = Field(default=5, ge=1, le=50)
    candidates: list[ComparableCandidate] | None = None
    include_shap_explanations: bool = True
    confidence_levels: list[float] = Field(default_factory=lambda: [0.80, 0.90, 0.95])

    @model_validator(mode="after")
    def validate_dates_and_currency(self) -> ValuationPredictRequest:
        for lvl in self.confidence_levels:
            if not (0.5 < lvl < 0.999):
                raise ValueError("confidence_levels entries must lie strictly in (0.5, 0.999)")
        if self.valuation_date < self.instrument.issue_date:
            raise ValueError("valuation_date cannot precede instrument issue_date")
        if self.valuation_date >= self.instrument.maturity_date:
            raise ValueError("valuation_date must be strictly before instrument maturity_date")
        if self.market_snapshot.benchmark_curve.currency != self.instrument.currency:
            raise ValueError(
                f"benchmark_curve currency ({self.market_snapshot.benchmark_curve.currency}) "
                f"must match instrument currency ({self.instrument.currency})"
            )
        return self


class ValuationPredictResponse(BaseModel):
    """Explainable ML-adjusted deterministic valuation response."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    valuation_date: date
    predicted_spread_bps: float
    predicted_credit_spread_bps: float | None = None
    predicted_liquidity_spread_bps: float | None = None
    spread_decomposition_note: str
    estimated_clean_price: Decimal
    estimated_dirty_price: Decimal
    estimated_ytm_pct: float
    accrued_interest: Decimal
    modified_duration: float
    macaulay_duration: float
    convexity: float
    dv01: float
    model_version: str
    feature_schema_version: str
    comparable_bonds: list[ComparableBondMatch] = Field(default_factory=list)
    comparable_baseline_spread_bps: float | None = None
    factors_increasing_spread: list[FeatureAttribution] = Field(default_factory=list)
    factors_decreasing_spread: list[FeatureAttribution] = Field(default_factory=list)
    shap_causality_disclaimer: str
    data_quality_warnings: list[str] = Field(default_factory=list)
    audit: AuditMetadata


ReliabilityStatus = Literal["HIGH", "MEDIUM", "LOW", "ABSTAIN"]


class BootstrapUncertaintyDiagnostics(BaseModel):
    """Epistemic ensemble variability across bootstrap resampled estimators."""

    model_config = ConfigDict(frozen=True)

    ensemble_size: int = Field(..., ge=1)
    ensemble_mean_spread_bps: float
    ensemble_std_spread_bps: float = Field(..., ge=0.0)
    quantiles_bps: dict[str, float]
    epistemic_note: str = (
        "Bootstrap ensemble variability captures epistemic model variance across training "
        "resamples and is not automatically a calibrated finite-sample coverage interval."
    )


class CalibratedIntervalLevel(BaseModel):
    """Split-conformal calibrated spread, price, and yield bounds at a nominal level."""

    model_config = ConfigDict(frozen=True)

    nominal_coverage: float = Field(..., gt=0.0, lt=1.0)
    conformal_quantile_bps: float = Field(..., ge=0.0)
    calibration_sample_size: int = Field(..., ge=1)
    calibration_stratum: str = "global"
    calibration_sample_sufficient: bool = True
    lower_spread_bps: float
    point_spread_bps: float
    upper_spread_bps: float
    lower_clean_price: Decimal
    point_clean_price: Decimal
    upper_clean_price: Decimal
    lower_dirty_price: Decimal
    point_dirty_price: Decimal
    upper_dirty_price: Decimal
    lower_ytm_pct: float
    point_ytm_pct: float
    upper_ytm_pct: float

    @model_validator(mode="after")
    def validate_monotonic_bounds(self) -> CalibratedIntervalLevel:
        if not (self.lower_spread_bps <= self.point_spread_bps <= self.upper_spread_bps):
            raise ValueError("spread bounds must satisfy lower <= point <= upper")
        if not (self.lower_clean_price <= self.point_clean_price <= self.upper_clean_price):
            raise ValueError("clean price bounds must satisfy lower <= point <= upper")
        if not (self.lower_dirty_price <= self.point_dirty_price <= self.upper_dirty_price):
            raise ValueError("dirty price bounds must satisfy lower <= point <= upper")
        if not (self.lower_ytm_pct <= self.point_ytm_pct <= self.upper_ytm_pct):
            raise ValueError("yield bounds must satisfy lower <= point <= upper")
        return self


class OODAssessment(BaseModel):
    """Comprehensive out-of-distribution, shift, and reliability assessment."""

    model_config = ConfigDict(frozen=True)

    is_ood: bool
    ood_score: float = Field(..., ge=0.0)
    ood_warning_threshold: float = Field(..., gt=0.0)
    ood_abstain_threshold: float = Field(..., gt=0.0)
    out_of_range_features: list[str] = Field(default_factory=list)
    unseen_issuer: bool = False
    unseen_sector: bool = False
    stale_market_data: bool = False
    comparable_count: int = Field(..., ge=0)
    min_comparable_distance: float | None = None
    reliability_status: ReliabilityStatus
    reliability_rationale: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ValuationUncertaintyResponse(BaseModel):
    """Response from POST /api/v1/valuation/uncertainty distinguishing uncertainty components."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    valuation_date: date
    abstained: bool
    abstention_reasons: list[str] = Field(default_factory=list)
    reliability_status: ReliabilityStatus
    point_spread_bps: float | None = None
    point_clean_price: Decimal | None = None
    point_dirty_price: Decimal | None = None
    point_ytm_pct: float | None = None
    bootstrap_uncertainty: BootstrapUncertaintyDiagnostics | None = None
    conformal_intervals: list[CalibratedIntervalLevel] = Field(default_factory=list)
    ood_assessment: OODAssessment
    calibration_version: str
    model_version: str
    exchangeability_caveat: str
    data_quality_warnings: list[str] = Field(default_factory=list)
    audit: AuditMetadata


class FullValuationReportResponse(BaseModel):
    """End-to-end machine-readable valuation report combining all BondIQ engines."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    valuation_date: date
    abstained: bool
    abstention_reasons: list[str] = Field(default_factory=list)
    reliability_status: ReliabilityStatus
    deterministic_risk_free: DeterministicValuationResult | None = None
    comparable_analysis: ComparableSearchResponse | None = None
    ml_valuation: ValuationPredictResponse | None = None
    uncertainty: ValuationUncertaintyResponse
    audit: AuditMetadata


class OrchestratedExplainability(BaseModel):
    """SHAP explainability summary bundled inside the full orchestrated valuation report."""

    model_config = ConfigDict(frozen=True)

    factors_increasing_spread: list[FeatureAttribution] = Field(default_factory=list)
    factors_decreasing_spread: list[FeatureAttribution] = Field(default_factory=list)
    shap_causality_disclaimer: str


class OrchestratedValuationReport(BaseModel):
    """Complete end-to-end auditable BondIQ valuation report (Prompt 6)."""

    model_config = ConfigDict(frozen=True)

    valuation_id: str
    request_id: str
    instrument: BondInstrument
    valuation_date: date
    valuation_timestamp: datetime
    market_data_timestamp: datetime

    abstained: bool
    abstention_reasons: list[str] = Field(default_factory=list)
    reliability_status: ReliabilityStatus

    clean_price: Decimal | None = None
    dirty_price: Decimal | None = None
    accrued_interest: Decimal | None = None
    ytm_pct: float | None = None
    modified_duration: float | None = None
    macaulay_duration: float | None = None
    convexity: float | None = None
    dv01: float | None = None

    point_spread_bps: float | None = None
    credit_spread_bps: float | None = None
    liquidity_spread_bps: float | None = None
    spread_decomposition_note: str

    prediction_intervals: list[CalibratedIntervalLevel] = Field(default_factory=list)
    bootstrap_uncertainty: BootstrapUncertaintyDiagnostics | None = None
    comparable_bonds: list[ComparableBondMatch] = Field(default_factory=list)
    comparable_baseline_spread_bps: float | None = None
    calibration_statistics: dict[str, Any] = Field(default_factory=dict)
    ood_assessment: OODAssessment
    explainability: OrchestratedExplainability | None = None
    data_quality_warnings: list[str] = Field(default_factory=list)

    model_version: str
    feature_schema_version: str
    calibrator_version: str
    engine_version: str
    market_data_version: str
    input_snapshot_sha256: str
    step_timings_ms: dict[str, float] = Field(default_factory=dict)

    persisted: bool = False
    persistence_status: str = "unconfigured_stateless"


class BatchValuationRequest(BaseModel):
    """Batch valuation request payload."""

    model_config = ConfigDict(frozen=True)

    items: list[ValuationPredictRequest] = Field(..., min_length=1, max_length=100)


class BatchValuationResponse(BaseModel):
    """Batch valuation response with aggregate latency telemetry."""

    model_config = ConfigDict(frozen=True)

    total_items: int
    succeeded_count: int
    abstained_count: int
    total_duration_ms: float
    reports: list[OrchestratedValuationReport]


class ValuationRequest(BaseModel):
    """Input payload for estimating fair value and uncertainty of an illiquid bond."""

    model_config = ConfigDict(frozen=True)

    instrument: BondInstrument
    valuation_date: date
    market_snapshot: MarketSnapshot
    confidence_level: float = Field(default=0.90, gt=0.5, lt=0.999)
    include_comparables: bool = True
    include_shap_explanations: bool = True


class DeterministicValuationResult(BaseModel):
    """Deterministic risk-free / baseline analytics produced by QuantLib."""

    model_config = ConfigDict(frozen=True)

    risk_free_clean_price: Decimal
    risk_free_dirty_price: Decimal
    accrued_interest: Decimal
    modified_duration: float
    macaulay_duration: float
    convexity: float
    dv01: float


class SpreadDecomposition(BaseModel):
    """Breakdown of estimated total spread into credit and liquidity components (in bps)."""

    model_config = ConfigDict(frozen=True)

    benchmark_yield_pct: float
    credit_spread_bps: float
    liquidity_spread_bps: float
    model_residual_bps: float = 0.0
    total_spread_bps: float


class ComparableBondMatch(BaseModel):
    """Liquid comparable bond peer selected for relative-value anchoring."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    issuer_id: str | None = None
    issuer_name: str
    currency: str = "INR"
    sector: str | None = None
    credit_rating: str | None = None
    seniority: str | None = None
    liquidity_tier: str | None = None
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    distance: float = Field(default=0.0, ge=0.0)
    weight: float = Field(default=0.0, ge=0.0, le=1.0)
    observed_spread_bps: float
    observed_clean_price: Decimal
    trade_recency_days: int = Field(..., ge=0)
    bid_ask_spread_bps: float | None = Field(default=None, ge=0.0)
    feature_contributions: dict[str, float] = Field(default_factory=dict)


class ComparableCandidate(BaseModel):
    """Observable candidate market bond record eligible for comparable screening."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str = Field(..., min_length=1)
    issuer_id: str = Field(..., min_length=1)
    issuer_name: str = Field(default="Unspecified Issuer")
    sector: str
    currency: str = Field(..., min_length=3, max_length=3)
    coupon_type: str = "FIXED"
    seniority: str
    credit_rating: str
    liquidity_tier: str = "LIQUID"
    coupon_rate: float = Field(..., ge=0.0, le=1.0)
    time_to_maturity_years: float = Field(..., gt=0.0)
    modified_duration: float | None = Field(default=None, ge=0.0)
    observed_spread_bps: float | None = None
    observed_clean_price: Decimal | None = None
    days_since_last_trade: int = Field(default=0, ge=0)
    bid_ask_spread_bps: float | None = Field(default=None, ge=0.0)
    observation_date: date | None = None


class ComparableFeatureWeights(BaseModel):
    """Configurable normalized feature distance weights for peer selection."""

    model_config = ConfigDict(frozen=True)

    rating: float = Field(default=0.30, ge=0.0)
    duration: float = Field(default=0.25, ge=0.0)
    time_to_maturity: float = Field(default=0.20, ge=0.0)
    coupon: float = Field(default=0.10, ge=0.0)
    sector: float = Field(default=0.10, ge=0.0)
    issuer: float = Field(default=0.05, ge=0.0)

    @model_validator(mode="after")
    def validate_positive_sum(self) -> ComparableFeatureWeights:
        if (
            self.rating
            + self.duration
            + self.time_to_maturity
            + self.coupon
            + self.sector
            + self.issuer
        ) <= 0.0:
            raise ValueError("At least one comparable feature weight must be positive")
        return self


class ComparableFilterConfig(BaseModel):
    """Hard eligibility constraints that cannot be bypassed by similarity scores."""

    model_config = ConfigDict(frozen=True)

    require_same_currency: bool = True
    require_compatible_coupon_type: bool = True
    require_compatible_seniority: bool = True
    require_same_sector: bool = False
    exclude_same_issuer: bool = False
    exclude_self_instrument_id: bool = True
    max_maturity_diff_years: float = Field(default=5.0, gt=0.0)
    max_staleness_days: int = Field(default=60, ge=0)
    min_distance: float = Field(default=1e-4, gt=0.0)
    distance_power: float = Field(default=1.0, gt=0.0, le=4.0)
    ood_distance_threshold: float = Field(default=1.25, gt=0.0)


class ComparableSpreadEstimate(BaseModel):
    """Inverse-distance weighted spread estimate and identifiability report."""

    model_config = ConfigDict(frozen=True)

    estimated_total_spread_bps: float | None = None
    decomposition_identifiable: bool = False
    estimated_credit_spread_bps: float | None = None
    estimated_liquidity_premium_bps: float | None = None
    identifiability_limitation: str | None = None
    baseline_clean_price: Decimal | None = None
    baseline_dirty_price: Decimal | None = None
    baseline_ytm_pct: float | None = None


class ComparableSelectionReport(BaseModel):
    """Audit diagnostics for candidate filtering, deduplication, and OOD checks."""

    model_config = ConfigDict(frozen=True)

    total_candidates_input: int = Field(..., ge=0)
    duplicates_removed: int = Field(default=0, ge=0)
    eligible_candidates_count: int = Field(default=0, ge=0)
    selected_count: int = Field(default=0, ge=0)
    filtered_out_reasons: dict[str, int] = Field(default_factory=dict)
    is_ood: bool = False
    min_peer_distance: float | None = None
    warnings: list[str] = Field(default_factory=list)


class ComparableSearchRequest(BaseModel):
    """API request payload for finding comparable bonds and baseline spread valuation."""

    model_config = ConfigDict(frozen=True)

    instrument: BondInstrument
    valuation_date: date
    top_k: int = Field(default=5, ge=1, le=50)
    target_modified_duration: float | None = Field(default=None, ge=0.0)
    benchmark_curve: YieldCurve | None = None
    flat_benchmark_yield: float | None = Field(default=None, ge=-0.05, le=1.0)
    weights: ComparableFeatureWeights = Field(default_factory=ComparableFeatureWeights)
    filters: ComparableFilterConfig = Field(default_factory=ComparableFilterConfig)
    candidates: list[ComparableCandidate] | None = Field(
        default=None,
        description="Optional explicit candidate pool; defaults to synthetic market dataset on disk",
    )


class ComparableSearchResponse(BaseModel):
    """Structured comparable selection, spread estimation, and baseline valuation response."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    valuation_date: date
    comparables: list[ComparableBondMatch]
    spread_estimate: ComparableSpreadEstimate
    report: ComparableSelectionReport
    audit: AuditMetadata


class FeatureAttribution(BaseModel):
    """SHAP feature contribution toward predicted spread (in bps)."""

    model_config = ConfigDict(frozen=True)

    feature_name: str
    feature_value: float | str
    shap_value_bps: float


class UncertaintyInterval(BaseModel):
    """Calibrated prediction interval around point spread and price estimates."""

    model_config = ConfigDict(frozen=True)

    confidence_level: float = Field(..., gt=0.5, lt=0.999)
    lower_clean_price: Decimal
    point_clean_price: Decimal
    upper_clean_price: Decimal
    lower_spread_bps: float
    point_spread_bps: float
    upper_spread_bps: float
    epistemic_std_bps: float = Field(..., ge=0.0)
    aleatoric_std_bps: float = Field(..., ge=0.0)
    calibration_method: str

    @model_validator(mode="after")
    def validate_interval_ordering(self) -> UncertaintyInterval:
        if not (self.lower_clean_price <= self.point_clean_price <= self.upper_clean_price):
            raise ValueError("price interval must satisfy lower <= point <= upper")
        if not (self.lower_spread_bps <= self.point_spread_bps <= self.upper_spread_bps):
            raise ValueError("spread interval must satisfy lower <= point <= upper")
        return self


class OODDiagnostics(BaseModel):
    """Out-of-distribution and reliability diagnostics for the valuation."""

    model_config = ConfigDict(frozen=True)

    is_ood: bool
    ood_score: float = Field(..., ge=0.0)
    ood_threshold: float = Field(..., gt=0.0)
    reliability_grade: str
    warnings: list[str] = Field(default_factory=list)


class ValuationResponse(BaseModel):
    """Complete explainable valuation output with uncertainty calibration and audit trail."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    valuation_date: date
    fair_clean_price: Decimal
    fair_dirty_price: Decimal
    estimated_ytm_pct: float
    deterministic: DeterministicValuationResult
    spread_decomposition: SpreadDecomposition
    uncertainty_interval: UncertaintyInterval
    ood_diagnostics: OODDiagnostics
    comparables: list[ComparableBondMatch] = Field(default_factory=list)
    shap_attributions: list[FeatureAttribution] = Field(default_factory=list)
    audit: AuditMetadata
