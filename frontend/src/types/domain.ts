export type EngineModuleStatus = "ready" | "scaffolded" | "degraded";
export type ReliabilityStatus = "HIGH" | "MEDIUM" | "LOW" | "ABSTAIN";

export interface DependencyHealth {
  name: string;
  status: "healthy" | "unconfigured" | "unreachable";
  detail?: string | null;
}

export interface ModuleReadiness {
  module_id: number;
  name: string;
  package_path: string;
  status: EngineModuleStatus;
  description: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  environment: string;
  timestamp: string;
  dependencies: DependencyHealth[];
  modules: ModuleReadiness[];
}

export interface YieldCurvePoint {
  tenor_years: number;
  rate: number;
}

export interface YieldCurve {
  curve_id: string;
  version?: string;
  currency: string;
  as_of_date: string;
  compounding?: "CONTINUOUS" | "ANNUAL" | "SEMI_ANNUAL" | "QUARTERLY";
  extrapolation_policy?: "RAISE" | "FLAT_WITH_WARNING" | "LINEAR_WITH_WARNING";
  source?: string;
  points: YieldCurvePoint[];
}

export interface BondInstrumentInput {
  instrument_id: string;
  isin?: string | null;
  issuer_id?: string | null;
  issuer_name: string;
  sector: string;
  currency: string;
  issue_date: string;
  maturity_date: string;
  face_value: string;
  redemption_value?: string | null;
  coupon_rate: number;
  coupon_type: "FIXED" | "ZERO_COUPON" | "FLOATING" | "STEP_UP";
  frequency: "ANNUAL" | "SEMI_ANNUAL" | "QUARTERLY" | "MONTHLY" | "ZERO";
  day_count: "ACT/ACT_ISDA" | "ACT/ACT_ICMA" | "ACT/365" | "ACT/360" | "30/360";
  business_day_convention: "UNADJUSTED" | "FOLLOWING" | "MODIFIED_FOLLOWING" | "PRECEDING" | "MODIFIED_PRECEDING";
  payment_calendar: "NULL" | "INDIA_NSE" | "US_GOVT" | "UK_LONDON" | "TARGET";
  credit_rating: string;
  seniority: "SENIOR_SECURED" | "SENIOR_UNSECURED" | "SUBORDINATED" | "JUNIOR_SUBORDINATED";
  liquidity_tier: "LIQUID" | "SEMI_LIQUID" | "ILLIQUID" | "HIGHLY_ILLIQUID";
  is_callable: boolean;
  is_putable: boolean;
  outstanding_amount?: string | null;
}

export interface OrchestrateValuationRequest {
  instrument: BondInstrumentInput;
  valuation_date: string;
  market_snapshot: {
    snapshot_id: string;
    as_of_timestamp: string;
    benchmark_curve: YieldCurve;
    market_volatility_index?: number | null;
  };
  trade_count_30d?: number | null;
  days_since_last_trade?: number | null;
  bid_ask_spread_bps?: number | null;
  is_stale_observation?: boolean | null;
  top_k_comparables: number;
  include_shap_explanations: boolean;
  confidence_levels: number[];
}

export interface CalibratedIntervalLevel {
  nominal_coverage: number;
  conformal_quantile_bps: number;
  calibration_sample_size: number;
  lower_spread_bps: number;
  point_spread_bps: number;
  upper_spread_bps: number;
  lower_clean_price: string;
  point_clean_price: string;
  upper_clean_price: string;
  lower_dirty_price: string;
  point_dirty_price: string;
  upper_dirty_price: string;
  lower_ytm_pct: number;
  point_ytm_pct: number;
  upper_ytm_pct: number;
}

export interface BootstrapUncertaintyDiagnostics {
  ensemble_size: number;
  ensemble_mean_spread_bps: number;
  ensemble_std_spread_bps: number;
  quantiles_bps: Record<string, number>;
  epistemic_note: string;
}

export interface ComparableBondMatch {
  instrument_id: string;
  issuer_id?: string | null;
  issuer_name: string;
  currency: string;
  sector?: string | null;
  credit_rating?: string | null;
  seniority?: string | null;
  liquidity_tier?: string | null;
  similarity_score: number;
  distance: number;
  weight: number;
  observed_spread_bps: number;
  observed_clean_price: string;
  trade_recency_days: number;
  bid_ask_spread_bps?: number | null;
  feature_contributions: Record<string, number>;
}

export interface OODAssessment {
  is_ood: boolean;
  ood_score: number;
  ood_warning_threshold: number;
  ood_abstain_threshold: number;
  out_of_range_features: string[];
  unseen_issuer: boolean;
  unseen_sector: boolean;
  stale_market_data: boolean;
  comparable_count: number;
  min_comparable_distance?: number | null;
  reliability_status: ReliabilityStatus;
  reliability_rationale: string[];
  warnings: string[];
}

export interface FeatureAttribution {
  feature_name: string;
  feature_value: number | string;
  shap_value_bps: number;
}

export interface OrchestratedExplainability {
  factors_increasing_spread: FeatureAttribution[];
  factors_decreasing_spread: FeatureAttribution[];
  shap_causality_disclaimer: string;
}

export interface OrchestratedValuationReport {
  valuation_id: string;
  request_id: string;
  instrument: BondInstrumentInput;
  valuation_date: string;
  valuation_timestamp: string;
  market_data_timestamp: string;
  abstained: boolean;
  abstention_reasons: string[];
  reliability_status: ReliabilityStatus;
  clean_price: string | null;
  dirty_price: string | null;
  accrued_interest: string | null;
  ytm_pct: number | null;
  modified_duration: number | null;
  macaulay_duration: number | null;
  convexity: number | null;
  dv01: number | null;
  point_spread_bps: number | null;
  credit_spread_bps: number | null;
  liquidity_spread_bps: number | null;
  spread_decomposition_note: string;
  prediction_intervals: CalibratedIntervalLevel[];
  bootstrap_uncertainty: BootstrapUncertaintyDiagnostics | null;
  comparable_bonds: ComparableBondMatch[];
  comparable_baseline_spread_bps: number | null;
  calibration_statistics: Record<string, unknown>;
  ood_assessment: OODAssessment;
  explainability: OrchestratedExplainability | null;
  data_quality_warnings: string[];
  model_version: string;
  feature_schema_version: string;
  calibrator_version: string;
  engine_version: string;
  market_data_version: string;
  input_snapshot_sha256: string;
  step_timings_ms: Record<string, number>;
  persisted: boolean;
  persistence_status: string;
}

export interface SensitivityScenarioResult {
  shock_bps: number;
  repriced_clean_price: string;
  repriced_dirty_price: string;
  actual_price_change: string;
  actual_pct_change: number;
  duration_estimated_change: string;
  duration_convexity_estimated_change: string;
  duration_approximation_error: string;
  duration_convexity_error: string;
}

export interface BondSensitivityResponse {
  instrument_id: string;
  settlement_date: string;
  base_clean_price: string;
  base_dirty_price: string;
  base_ytm_pct: number;
  macaulay_duration: number;
  modified_duration: number;
  convexity: number;
  dv01: number;
  scenarios: SensitivityScenarioResult[];
  warnings: string[];
}

export interface CalibrationLevelDiagnostic {
  nominal_coverage: number;
  conformal_quantile_bps: number;
  empirical_coverage: number;
  coverage_error: number;
  avg_interval_width_bps: number;
  interval_score: number;
  stratified: Record<
    string,
    Record<
      string,
      {
        count: number;
        empirical_coverage: number;
        coverage_error: number;
        avg_width_bps: number;
      }
    >
  >;
}

export interface CalibrationRegimeDiagnostic {
  sample_count: number;
  mae_bps: number;
  levels: Record<string, CalibrationLevelDiagnostic>;
}

export interface DashboardAnalyticsResponse {
  is_demo_data: boolean;
  telemetry_source: string;
  kpis: {
    total_bonds_evaluated: number;
    successful_valuations: number;
    low_reliability_valuations: number;
    abstained_valuations: number;
    avg_interval_width_90_bps: number;
    latest_market_data_timestamp: string;
  };
  valuation_trends: Array<{
    label: string;
    timestamp: string;
    clean_price: number | null;
    spread_bps: number | null;
    reliability_status: ReliabilityStatus;
  }>;
  reliability_distribution: Array<{
    status: ReliabilityStatus;
    count: number;
  }>;
  recent_runs: Array<{
    valuation_id: string;
    instrument_id: string;
    valuation_date: string;
    valuation_timestamp: string;
    abstained: boolean;
    reliability_status: ReliabilityStatus;
    clean_price: number | null;
    point_spread_bps: number | null;
    interval_width_90_bps: number | null;
  }>;
  model_version: string | null;
  feature_schema_version: string | null;
  selected_algorithms: Record<string, string>;
  global_shap_importance: Array<{
    feature_name: string;
    mean_abs_shap_bps: number;
  }>;
  shap_causality_disclaimer?: string;
  calibration_diagnostics: {
    calibration_version?: string;
    calibration_sample_size?: number;
    conformal_quantiles_bps?: Record<string, number>;
    exchangeability_caveat?: string;
    regimes?: Record<string, CalibrationRegimeDiagnostic>;
  };
  credit_spread_distribution: Array<{
    bucket_bps: string;
    count: number;
  }>;
  actual_vs_predicted_sample: Array<{
    instrument_id: string;
    credit_rating: string;
    liquidity_tier: string;
    actual_spread_bps: number;
    predicted_spread_bps: number;
    lower_90_bps: number;
    upper_90_bps: number;
    covered_90: boolean;
  }>;
  yield_curves: Record<string, Array<{ tenor_years: number; rate_pct: number }>>;
  yield_curve_as_of_date: string;
}
