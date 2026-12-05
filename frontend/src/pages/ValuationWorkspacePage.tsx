import { useState, type FormEvent } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Calculator,
  Loader2,
  ShieldOff,
} from "lucide-react";

import { ReliabilityBadge } from "../components/ReliabilityBadge";
import type { TerminalTab } from "../components/Header";
import type {
  BondInstrumentInput,
  OrchestratedValuationReport,
  OrchestrateValuationRequest,
  YieldCurvePoint,
} from "../types/domain";
import { formatBps, formatNumber, formatTimestamp } from "../utils/format";

interface ValuationWorkspacePageProps {
  analyticsCurves: Record<string, Array<{ tenor_years: number; rate_pct: number }>>;
  curveAsOfDate: string;
  onSubmitValuation: (payload: OrchestrateValuationRequest) => Promise<void>;
  loading: boolean;
  apiError: string | null;
  report: OrchestratedValuationReport | null;
  onNavigate: (tab: TerminalTab) => void;
}

interface FormState {
  instrument_id: string;
  issuer_id: string;
  issuer_name: string;
  sector: string;
  currency: "INR" | "USD" | "EUR";
  face_value: string;
  coupon_rate_pct: string;
  issue_date: string;
  maturity_date: string;
  settlement_date: string;
  coupon_type: BondInstrumentInput["coupon_type"];
  frequency: BondInstrumentInput["frequency"];
  day_count: BondInstrumentInput["day_count"];
  business_day_convention: BondInstrumentInput["business_day_convention"];
  payment_calendar: BondInstrumentInput["payment_calendar"];
  credit_rating: string;
  seniority: BondInstrumentInput["seniority"];
  liquidity_tier: BondInstrumentInput["liquidity_tier"];
  is_callable: boolean;
  is_putable: boolean;
  outstanding_amount: string;
  days_since_last_trade: string;
  trade_count_30d: string;
  bid_ask_spread_bps: string;
  market_volatility_index: string;
  market_snapshot_timestamp: string;
}

const PRESETS: Record<string, FormState> = {
  illiquid_inr: {
    instrument_id: "INFRA_ILLIQ_2029",
    issuer_id: "ISS_0001",
    issuer_name: "Deccan Infrastructure Finance Ltd",
    sector: "Infrastructure",
    currency: "INR",
    face_value: "1000.00",
    coupon_rate_pct: "8.80",
    issue_date: "2023-06-10",
    maturity_date: "2029-06-10",
    settlement_date: "2026-06-10",
    coupon_type: "FIXED",
    frequency: "SEMI_ANNUAL",
    day_count: "ACT/365",
    business_day_convention: "UNADJUSTED",
    payment_calendar: "INDIA_NSE",
    credit_rating: "A-",
    seniority: "SENIOR_UNSECURED",
    liquidity_tier: "ILLIQUID",
    is_callable: false,
    is_putable: false,
    outstanding_amount: "250000000",
    days_since_last_trade: "24",
    trade_count_30d: "2",
    bid_ask_spread_bps: "52",
    market_volatility_index: "15.8",
    market_snapshot_timestamp: "2026-06-10T10:30:00Z",
  },
  liquid_usd: {
    instrument_id: "UTIL_LIQ_USD_2030",
    issuer_id: "ISS_0012",
    issuer_name: "Pacific Grid Utilities Corp",
    sector: "Utilities",
    currency: "USD",
    face_value: "1000.00",
    coupon_rate_pct: "5.40",
    issue_date: "2024-06-10",
    maturity_date: "2030-06-10",
    settlement_date: "2026-06-10",
    coupon_type: "FIXED",
    frequency: "SEMI_ANNUAL",
    day_count: "30/360",
    business_day_convention: "MODIFIED_FOLLOWING",
    payment_calendar: "US_GOVT",
    credit_rating: "AA",
    seniority: "SENIOR_SECURED",
    liquidity_tier: "LIQUID",
    is_callable: false,
    is_putable: false,
    outstanding_amount: "750000000",
    days_since_last_trade: "1",
    trade_count_30d: "42",
    bid_ask_spread_bps: "6",
    market_volatility_index: "14.2",
    market_snapshot_timestamp: "2026-06-10T10:30:00Z",
  },
  callable_abstain: {
    instrument_id: "CALLABLE_EXOTIC_2031",
    issuer_id: "ISS_0099",
    issuer_name: "Horizon Structured Credit",
    sector: "RealEstate",
    currency: "INR",
    face_value: "1000.00",
    coupon_rate_pct: "10.25",
    issue_date: "2024-06-10",
    maturity_date: "2031-06-10",
    settlement_date: "2026-06-10",
    coupon_type: "FIXED",
    frequency: "ANNUAL",
    day_count: "ACT/365",
    business_day_convention: "UNADJUSTED",
    payment_calendar: "NULL",
    credit_rating: "BBB-",
    seniority: "SUBORDINATED",
    liquidity_tier: "HIGHLY_ILLIQUID",
    is_callable: true,
    is_putable: false,
    outstanding_amount: "120000000",
    days_since_last_trade: "75",
    trade_count_30d: "0",
    bid_ask_spread_bps: "120",
    market_volatility_index: "21.0",
    market_snapshot_timestamp: "2026-06-10T10:30:00Z",
  },
};

const RATINGS = [
  "AAA",
  "AA+",
  "AA",
  "AA-",
  "A+",
  "A",
  "A-",
  "BBB+",
  "BBB",
  "BBB-",
  "BB+",
  "BB",
  "BB-",
  "B+",
  "B",
  "B-",
  "CCC",
  "UNRATED",
];

const SECTORS = [
  "Infrastructure",
  "Financials",
  "Utilities",
  "Energy",
  "Manufacturing",
  "Telecom",
  "RealEstate",
  "Healthcare",
];

export function ValuationWorkspacePage({
  analyticsCurves,
  curveAsOfDate,
  onSubmitValuation,
  loading,
  apiError,
  report,
  onNavigate,
}: ValuationWorkspacePageProps) {
  const [form, setForm] = useState<FormState>(PRESETS.illiquid_inr);
  const [validationError, setValidationError] = useState<string | null>(null);

  const handleField = <K extends keyof FormState>(key: K, val: FormState[K]) => {
    setForm((prev) => ({ ...prev, [key]: val }));
    setValidationError(null);
  };

  const handlePreset = (key: string) => {
    if (PRESETS[key]) {
      setForm(PRESETS[key]);
      setValidationError(null);
    }
  };

  const validateAndSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const faceNum = Number(form.face_value);
    const couponPct = Number(form.coupon_rate_pct);

    if (!form.instrument_id.trim() || !form.issuer_name.trim()) {
      setValidationError("Bond Identifier and Issuer Name are required.");
      return;
    }
    if (!Number.isFinite(faceNum) || faceNum <= 0) {
      setValidationError("Face value must be strictly positive.");
      return;
    }
    if (!Number.isFinite(couponPct) || couponPct < 0 || couponPct > 100) {
      setValidationError("Coupon rate (%) must be between 0 and 100.");
      return;
    }
    if (form.coupon_type === "ZERO_COUPON" && couponPct !== 0) {
      setValidationError("Zero-coupon bonds must have a 0% coupon rate.");
      return;
    }
    if (form.maturity_date <= form.issue_date) {
      setValidationError("Maturity date must be strictly after issue date.");
      return;
    }
    if (form.settlement_date < form.issue_date) {
      setValidationError("Settlement date cannot precede issue date.");
      return;
    }
    if (form.settlement_date >= form.maturity_date) {
      setValidationError("Settlement date must be strictly before maturity date.");
      return;
    }

    const rawCurve = analyticsCurves[form.currency] ?? [
      { tenor_years: 0.25, rate_pct: 6.4 },
      { tenor_years: 1.0, rate_pct: 6.55 },
      { tenor_years: 5.0, rate_pct: 6.88 },
      { tenor_years: 10.0, rate_pct: 7.02 },
      { tenor_years: 20.0, rate_pct: 7.05 },
    ];
    const points: YieldCurvePoint[] = rawCurve.map((pt) => ({
      tenor_years: pt.tenor_years,
      rate: Number((pt.rate_pct / 100).toFixed(6)),
    }));

    const outNum = form.outstanding_amount.trim()
      ? Number(form.outstanding_amount)
      : null;
    if (outNum !== null && (!Number.isFinite(outNum) || outNum <= 0)) {
      setValidationError("Outstanding issue size must be a positive number.");
      return;
    }

    const effectiveSnapTs =
      form.market_snapshot_timestamp.trim() || `${form.settlement_date}T10:30:00Z`;

    const payload: OrchestrateValuationRequest = {
      instrument: {
        instrument_id: form.instrument_id.trim(),
        issuer_id: form.issuer_id.trim() || null,
        issuer_name: form.issuer_name.trim(),
        sector: form.sector,
        currency: form.currency,
        issue_date: form.issue_date,
        maturity_date: form.maturity_date,
        face_value: faceNum.toFixed(2),
        coupon_rate: Number((couponPct / 100).toFixed(6)),
        coupon_type: form.coupon_type,
        frequency: form.frequency,
        day_count: form.day_count,
        business_day_convention: form.business_day_convention,
        payment_calendar: form.payment_calendar,
        credit_rating: form.credit_rating,
        seniority: form.seniority,
        liquidity_tier: form.liquidity_tier,
        is_callable: form.is_callable,
        is_putable: form.is_putable,
        outstanding_amount: outNum !== null ? outNum.toFixed(0) : null,
      },
      valuation_date: form.settlement_date,
      market_snapshot: {
        snapshot_id: `SNAP_${form.currency}_${curveAsOfDate || form.settlement_date}`,
        as_of_timestamp: effectiveSnapTs,
        benchmark_curve: {
          curve_id: `SYNTH_${form.currency}_${curveAsOfDate || form.settlement_date}`,
          version: "1.0.0",
          currency: form.currency,
          as_of_date: curveAsOfDate || form.settlement_date,
          compounding: "CONTINUOUS",
          extrapolation_policy: "FLAT_WITH_WARNING",
          source: "SYNTHETIC_ASSUMPTION",
          points,
        },
        market_volatility_index: form.market_volatility_index
          ? Number(form.market_volatility_index)
          : null,
      },
      trade_count_30d: form.trade_count_30d ? Number(form.trade_count_30d) : null,
      days_since_last_trade: form.days_since_last_trade
        ? Number(form.days_since_last_trade)
        : null,
      bid_ask_spread_bps: form.bid_ask_spread_bps
        ? Number(form.bid_ask_spread_bps)
        : null,
      is_stale_observation: form.days_since_last_trade
        ? Number(form.days_since_last_trade) > 14
        : null,
      top_k_comparables: 5,
      include_shap_explanations: true,
      confidence_levels: [0.8, 0.9, 0.95],
    };

    await onSubmitValuation(payload);
  };

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      {/* Left: Bond Input Form */}
      <form
        onSubmit={validateAndSubmit}
        className="space-y-4 rounded-xl border border-slate-800/90 bg-[#0c1424] p-5 xl:col-span-5"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Bond Security &amp; Market Inputs
            </h2>
            <p className="text-[11px] text-slate-400">
              Submits directly to <code className="text-teal-300">/api/v1/valuations/orchestrate</code>
            </p>
          </div>
          <select
            aria-label="Load Bond Preset"
            onChange={(e) => handlePreset(e.target.value)}
            defaultValue="illiquid_inr"
            className="rounded-md border border-slate-700 bg-[#070c17] px-2.5 py-1 text-[11px] text-slate-200 focus:border-teal-400 focus:outline-none"
          >
            <option value="illiquid_inr">Preset: Illiquid INR Infra</option>
            <option value="liquid_usd">Preset: Liquid USD Utility</option>
            <option value="callable_abstain">Preset: Callable (Abstain)</option>
          </select>
        </div>

        {(validationError || apiError) && (
          <div className="flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
            <span>{validationError || apiError}</span>
          </div>
        )}

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <Field label="Bond Identifier">
            <input
              type="text"
              value={form.instrument_id}
              onChange={(e) => handleField("instrument_id", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>
          <Field label="Issuer ID">
            <input
              type="text"
              value={form.issuer_id}
              onChange={(e) => handleField("issuer_id", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>
          <Field label="Issuer Name" span2>
            <input
              type="text"
              value={form.issuer_name}
              onChange={(e) => handleField("issuer_name", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>

          <Field label="Face Value">
            <input
              type="number"
              step="0.01"
              value={form.face_value}
              onChange={(e) => handleField("face_value", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>
          <Field label="Coupon Rate (%)">
            <input
              type="number"
              step="0.01"
              value={form.coupon_rate_pct}
              onChange={(e) => handleField("coupon_rate_pct", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>

          <Field label="Issue Date">
            <input
              type="date"
              value={form.issue_date}
              onChange={(e) => handleField("issue_date", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>
          <Field label="Settlement Date">
            <input
              type="date"
              value={form.settlement_date}
              onChange={(e) => handleField("settlement_date", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>
          <Field label="Maturity Date">
            <input
              type="date"
              value={form.maturity_date}
              onChange={(e) => handleField("maturity_date", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>
          <Field label="Currency">
            <select
              value={form.currency}
              onChange={(e) =>
                handleField("currency", e.target.value as FormState["currency"])
              }
              className={INPUT_CLS}
            >
              <option value="INR">INR</option>
              <option value="USD">USD</option>
              <option value="EUR">EUR</option>
            </select>
          </Field>

          <Field label="Coupon Frequency">
            <select
              value={form.frequency}
              onChange={(e) =>
                handleField("frequency", e.target.value as FormState["frequency"])
              }
              className={INPUT_CLS}
            >
              <option value="ANNUAL">ANNUAL</option>
              <option value="SEMI_ANNUAL">SEMI_ANNUAL</option>
              <option value="QUARTERLY">QUARTERLY</option>
              <option value="ZERO">ZERO</option>
            </select>
          </Field>
          <Field label="Day-Count Convention">
            <select
              value={form.day_count}
              onChange={(e) =>
                handleField("day_count", e.target.value as FormState["day_count"])
              }
              className={INPUT_CLS}
            >
              <option value="ACT/365">ACT/365</option>
              <option value="30/360">30/360</option>
              <option value="ACT/360">ACT/360</option>
              <option value="ACT/ACT_ICMA">ACT/ACT_ICMA</option>
              <option value="ACT/ACT_ISDA">ACT/ACT_ISDA</option>
            </select>
          </Field>

          <Field label="Credit Rating">
            <select
              value={form.credit_rating}
              onChange={(e) => handleField("credit_rating", e.target.value)}
              className={INPUT_CLS}
            >
              {RATINGS.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Seniority">
            <select
              value={form.seniority}
              onChange={(e) =>
                handleField("seniority", e.target.value as FormState["seniority"])
              }
              className={INPUT_CLS}
            >
              <option value="SENIOR_SECURED">SENIOR_SECURED</option>
              <option value="SENIOR_UNSECURED">SENIOR_UNSECURED</option>
              <option value="SUBORDINATED">SUBORDINATED</option>
              <option value="JUNIOR_SUBORDINATED">JUNIOR_SUBORDINATED</option>
            </select>
          </Field>

          <Field label="Sector">
            <select
              value={form.sector}
              onChange={(e) => handleField("sector", e.target.value)}
              className={INPUT_CLS}
            >
              {SECTORS.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Liquidity Tier">
            <select
              value={form.liquidity_tier}
              onChange={(e) =>
                handleField(
                  "liquidity_tier",
                  e.target.value as FormState["liquidity_tier"]
                )
              }
              className={INPUT_CLS}
            >
              <option value="LIQUID">LIQUID</option>
              <option value="SEMI_LIQUID">SEMI_LIQUID</option>
              <option value="ILLIQUID">ILLIQUID</option>
              <option value="HIGHLY_ILLIQUID">HIGHLY_ILLIQUID</option>
            </select>
          </Field>

          <Field label="Days Since Last Trade">
            <input
              type="number"
              min="0"
              value={form.days_since_last_trade}
              onChange={(e) => handleField("days_since_last_trade", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>
          <Field label="Bid-Ask Spread (bps)">
            <input
              type="number"
              min="0"
              step="0.5"
              value={form.bid_ask_spread_bps}
              onChange={(e) => handleField("bid_ask_spread_bps", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>

          <Field label="Business-Day Convention">
            <select
              value={form.business_day_convention}
              onChange={(e) =>
                handleField(
                  "business_day_convention",
                  e.target.value as FormState["business_day_convention"]
                )
              }
              className={INPUT_CLS}
            >
              <option value="UNADJUSTED">UNADJUSTED</option>
              <option value="FOLLOWING">FOLLOWING</option>
              <option value="MODIFIED_FOLLOWING">MODIFIED_FOLLOWING</option>
              <option value="PRECEDING">PRECEDING</option>
              <option value="MODIFIED_PRECEDING">MODIFIED_PRECEDING</option>
            </select>
          </Field>
          <Field label="Payment Calendar">
            <select
              value={form.payment_calendar}
              onChange={(e) =>
                handleField(
                  "payment_calendar",
                  e.target.value as FormState["payment_calendar"]
                )
              }
              className={INPUT_CLS}
            >
              <option value="NULL">NULL</option>
              <option value="INDIA_NSE">INDIA_NSE</option>
              <option value="US_GOVT">US_GOVT</option>
              <option value="UK_LONDON">UK_LONDON</option>
              <option value="TARGET">TARGET</option>
            </select>
          </Field>

          <Field label="Outstanding Size">
            <input
              type="number"
              min="1"
              step="1000000"
              value={form.outstanding_amount}
              onChange={(e) => handleField("outstanding_amount", e.target.value)}
              className={INPUT_CLS}
            />
          </Field>
          <Field label="Market Snapshot Timestamp (UTC)">
            <input
              type="text"
              value={form.market_snapshot_timestamp}
              onChange={(e) => handleField("market_snapshot_timestamp", e.target.value)}
              placeholder="YYYY-MM-DDTHH:MM:SSZ"
              className={INPUT_CLS}
            />
          </Field>
        </div>

        <div className="flex flex-wrap items-center gap-4 pt-1 text-xs text-slate-300">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={form.is_callable}
              onChange={(e) => handleField("is_callable", e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-700 bg-slate-900 text-teal-500"
            />
            Embedded Call Option (abstains)
          </label>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={form.is_putable}
              onChange={(e) => handleField("is_putable", e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-700 bg-slate-900 text-teal-500"
            />
            Embedded Put Option (abstains)
          </label>
        </div>

        <button
          type="submit"
          disabled={loading}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-sky-500 to-teal-500 px-4 py-2.5 text-xs font-bold uppercase tracking-wider text-slate-950 transition hover:brightness-110 disabled:opacity-60"
        >
          {loading ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              Running 14-Step Valuation...
            </>
          ) : (
            <>
              <Calculator className="h-4 w-4" />
              Run BondIQ Valuation
            </>
          )}
        </button>
      </form>

      {/* Right: Valuation Output Panel */}
      <div className="space-y-5 xl:col-span-7">
        {!report ? (
          <div className="flex min-h-[420px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-[#0c1424]/70 p-8 text-center">
            <Calculator className="h-10 w-10 text-teal-400/70" />
            <h3 className="mt-3 text-sm font-semibold text-slate-200">
              Ready for Illiquid Fixed-Income Valuation
            </h3>
            <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-400">
              Configure security terms on the left and click{" "}
              <span className="font-semibold text-teal-300">Run BondIQ Valuation</span> to execute
              QuantLib pricing, comparable peer selection, XGBoost spread inference, SHAP
              attributions, and split-conformal calibration.
            </p>
          </div>
        ) : (
          <>
            {/* Status & Header Strip */}
            <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="font-mono text-base font-bold text-slate-50">
                      {report.instrument.instrument_id}
                    </h2>
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-sky-300">
                      {report.instrument.currency}
                    </span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                      {report.instrument.credit_rating}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-400">
                    {report.instrument.issuer_name} · Valuation {report.valuation_date} · Run{" "}
                    <span className="font-mono text-slate-300">
                      {report.valuation_id.slice(0, 8)}
                    </span>
                  </p>
                </div>
                <ReliabilityBadge status={report.reliability_status} size="lg" />
              </div>

              {/* Abstention Alert */}
              {report.abstained ? (
                <div className="mt-4 rounded-lg border border-rose-500/40 bg-rose-500/10 p-4">
                  <div className="flex items-start gap-2.5">
                    <ShieldOff className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
                    <div>
                      <h3 className="text-sm font-semibold text-rose-200">
                        Valuation Abstained — Price Output Suppressed
                      </h3>
                      <p className="mt-1 text-xs text-rose-300">
                        BondIQ refused to emit a point valuation under reliability and structural
                        safety rules:
                      </p>
                      <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-rose-200">
                        {report.abstention_reasons.map((reason, idx) => (
                          <li key={idx}>{reason}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                </div>
              ) : (
                <>
                  {/* Primary Pricing Grid */}
                  <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <ValueBox
                      label="Fair Clean Price"
                      value={formatNumber(report.clean_price, 4)}
                      accent="teal"
                    />
                    <ValueBox
                      label="Fair Dirty Price"
                      value={formatNumber(report.dirty_price, 4)}
                      accent="sky"
                    />
                    <ValueBox
                      label="Accrued Interest"
                      value={formatNumber(report.accrued_interest, 4)}
                    />
                    <ValueBox
                      label="Yield to Maturity"
                      value={
                        report.ytm_pct !== null
                          ? `${report.ytm_pct.toFixed(4)}%`
                          : "—"
                      }
                      accent="teal"
                    />
                    <ValueBox
                      label="Predicted Spread"
                      value={formatBps(report.point_spread_bps, 2)}
                      accent="sky"
                    />
                    <ValueBox
                      label="Credit Spread (Aux)"
                      value={formatBps(report.credit_spread_bps, 2)}
                    />
                    <ValueBox
                      label="Liquidity Spread (Aux)"
                      value={formatBps(report.liquidity_spread_bps, 2)}
                    />
                    <ValueBox
                      label="Mod Duration / DV01"
                      value={`${formatNumber(report.modified_duration, 2)}y / ${formatNumber(
                        report.dv01,
                        4
                      )}`}
                    />
                  </div>
                </>
              )}
            </div>

            {/* Prediction Intervals Table (80%, 90%, 95%) */}
            {!report.abstained && report.prediction_intervals.length > 0 && (
              <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
                <div className="mb-3 flex items-center justify-between">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-100">
                      Calibrated Conformal Prediction Intervals
                    </h3>
                    <p className="text-xs text-slate-400">
                      Split-conformal spread intervals inverted monotonically through QuantLib DCF
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => onNavigate("uncertainty")}
                    className="inline-flex items-center gap-1 text-xs font-medium text-teal-300 hover:text-teal-200"
                  >
                    Deep Uncertainty View
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                      <tr>
                        <th className="py-2 pr-3">Nominal Coverage</th>
                        <th className="py-2 pr-3">Spread Interval (bps)</th>
                        <th className="py-2 pr-3">Clean Price Range</th>
                        <th className="py-2 pr-3">Dirty Price Range</th>
                        <th className="py-2">YTM Range</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                      {report.prediction_intervals.map((iv) => (
                        <tr key={iv.nominal_coverage}>
                          <td className="py-2.5 pr-3 font-semibold text-sky-300">
                            {Math.round(iv.nominal_coverage * 100)}% (±
                            {iv.conformal_quantile_bps.toFixed(1)} bps)
                          </td>
                          <td className="py-2.5 pr-3 text-slate-100">
                            [{iv.lower_spread_bps.toFixed(1)},{" "}
                            <span className="text-teal-300">{iv.point_spread_bps.toFixed(1)}</span>,{" "}
                            {iv.upper_spread_bps.toFixed(1)}]
                          </td>
                          <td className="py-2.5 pr-3 text-slate-100">
                            [{formatNumber(iv.lower_clean_price, 2)} –{" "}
                            {formatNumber(iv.upper_clean_price, 2)}]
                          </td>
                          <td className="py-2.5 pr-3 text-slate-300">
                            [{formatNumber(iv.lower_dirty_price, 2)} –{" "}
                            {formatNumber(iv.upper_dirty_price, 2)}]
                          </td>
                          <td className="py-2.5 text-slate-300">
                            {iv.lower_ytm_pct.toFixed(2)}% – {iv.upper_ytm_pct.toFixed(2)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {/* Warnings, OOD Rationale & Audit Footer */}
            <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Reliability Rationale &amp; Data Quality Warnings
                </h3>
                <div className="flex gap-3 text-xs">
                  <button
                    type="button"
                    onClick={() => onNavigate("comparables")}
                    className="text-sky-300 hover:underline"
                  >
                    View {report.comparable_bonds.length} Comparables
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate("explainability")}
                    className="text-teal-300 hover:underline"
                  >
                    View SHAP &amp; Sensitivity
                  </button>
                </div>
              </div>

              <ul className="space-y-1 text-xs text-slate-300">
                {report.ood_assessment.reliability_rationale.map((r, i) => (
                  <li key={`rat-${i}`} className="flex items-start gap-2">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-sky-400" />
                    <span>{r}</span>
                  </li>
                ))}
                {report.data_quality_warnings.map((w, i) => (
                  <li key={`warn-${i}`} className="flex items-start gap-2 text-amber-200">
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                    <span>{w}</span>
                  </li>
                ))}
              </ul>

              <div className="border-t border-slate-800 pt-2.5 font-mono text-[10px] text-slate-500">
                Model: {report.model_version} · Schema: v{report.feature_schema_version} ·
                Calibrator: v{report.calibrator_version} · Snapshot:{" "}
                {report.input_snapshot_sha256.slice(0, 12)} · Persisted:{" "}
                {report.persistence_status} · Valuation TS:{" "}
                {formatTimestamp(report.valuation_timestamp)}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

const INPUT_CLS =
  "w-full rounded-md border border-slate-700/80 bg-[#070c17] px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-teal-400 focus:outline-none";

function Field({
  label,
  children,
  span2 = false,
}: {
  label: string;
  children: JSX.Element;
  span2?: boolean;
}) {
  return (
    <label className={`block space-y-1 ${span2 ? "sm:col-span-2" : ""}`}>
      <span className="text-[11px] font-medium text-slate-400">{label}</span>
      {children}
    </label>
  );
}

function ValueBox({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: "teal" | "sky";
}) {
  const color =
    accent === "teal"
      ? "text-teal-300"
      : accent === "sky"
      ? "text-sky-300"
      : "text-slate-100";
  return (
    <div className="rounded-lg border border-slate-800 bg-[#070c17] p-3">
      <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
        {label}
      </div>
      <div className={`mt-1 font-mono text-sm font-bold tabular-nums ${color}`}>
        {value}
      </div>
    </div>
  );
}
