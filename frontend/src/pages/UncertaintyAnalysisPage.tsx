import { useState } from "react";
import { AlertCircle, ArrowRight, Info } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { ReliabilityBadge } from "../components/ReliabilityBadge";
import type { TerminalTab } from "../components/Header";
import type {
  DashboardAnalyticsResponse,
  OrchestratedValuationReport,
} from "../types/domain";
import { formatNumber } from "../utils/format";

interface UncertaintyAnalysisPageProps {
  analytics: DashboardAnalyticsResponse | null;
  report: OrchestratedValuationReport | null;
  onNavigate: (tab: TerminalTab) => void;
}

const REGIME_LABELS: Record<string, string> = {
  iid_test: "IID Test",
  future_time_seen_issuers: "Future Time",
  unseen_issuers: "Unseen Issuers",
  simulated_stress_periods: "Stress Periods",
};

export function UncertaintyAnalysisPage({
  analytics,
  report,
  onNavigate,
}: UncertaintyAnalysisPageProps) {
  const [selectedRegime, setSelectedRegime] = useState<string>("iid_test");

  const calDiag = analytics?.calibration_diagnostics;
  const regimes = calDiag?.regimes ?? {};
  const regimeKeys = Object.keys(regimes);

  // Build calibration curve dataset comparing Nominal vs Empirical Coverage across regimes
  const calibrationCurveData = [0.8, 0.9, 0.95].map((nom) => {
    const key = `${Math.round(nom * 100)}%`;
    return {
      nominal_pct: Math.round(nom * 100),
      ideal: Number((nom * 100).toFixed(1)),
      iid_test: regimes.iid_test?.levels[key]
        ? Number((regimes.iid_test.levels[key].empirical_coverage * 100).toFixed(2))
        : null,
      future_time_seen_issuers: regimes.future_time_seen_issuers?.levels[key]
        ? Number(
            (regimes.future_time_seen_issuers.levels[key].empirical_coverage * 100).toFixed(2)
          )
        : null,
      unseen_issuers: regimes.unseen_issuers?.levels[key]
        ? Number((regimes.unseen_issuers.levels[key].empirical_coverage * 100).toFixed(2))
        : null,
      simulated_stress_periods: regimes.simulated_stress_periods?.levels[key]
        ? Number(
            (regimes.simulated_stress_periods.levels[key].empirical_coverage * 100).toFixed(2)
          )
        : null,
    };
  });

  const activeRegimeData = regimes[selectedRegime] ?? regimes[regimeKeys[0] ?? ""];
  const widthChartData = activeRegimeData
    ? ["80%", "90%", "95%"].map((lvl) => ({
        level: lvl,
        nominal_cov_pct: Math.round((activeRegimeData.levels[lvl]?.nominal_coverage ?? 0) * 100),
        observed_cov_pct: Number(
          ((activeRegimeData.levels[lvl]?.empirical_coverage ?? 0) * 100).toFixed(2)
        ),
        avg_width_bps: activeRegimeData.levels[lvl]?.avg_interval_width_bps ?? 0,
        interval_score: activeRegimeData.levels[lvl]?.interval_score ?? 0,
      }))
    : [];

  const bootstrapChartData = report?.bootstrap_uncertainty
    ? Object.entries(report.bootstrap_uncertainty.quantiles_bps).map(([k, v]) => ({
        quantile: k.toUpperCase(),
        spread_bps: v,
      }))
    : [];

  const intervalBarData =
    report && !report.abstained
      ? report.prediction_intervals.map((iv) => ({
          level: `${Math.round(iv.nominal_coverage * 100)}%`,
          lower_spread: iv.lower_spread_bps,
          point_spread: iv.point_spread_bps,
          upper_spread: iv.upper_spread_bps,
          lower_price: Number(iv.lower_clean_price),
          point_price: Number(iv.point_clean_price),
          upper_price: Number(iv.upper_clean_price),
        }))
      : [];

  const scatterData = (analytics?.actual_vs_predicted_sample ?? []).map((pt) => ({
    actual: pt.actual_spread_bps,
    predicted: pt.predicted_spread_bps,
    instrument_id: pt.instrument_id,
    rating: pt.credit_rating,
  }));

  return (
    <div className="space-y-6">
      {/* Exchangeability Caveat */}
      <div className="flex items-start gap-2.5 rounded-xl border border-sky-500/30 bg-sky-500/10 p-4 text-xs text-sky-100">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" />
        <div>
          <span className="font-semibold">Conformal Calibration Guarantee &amp; Scope: </span>
          {calDiag?.exchangeability_caveat ??
            "Finite-sample split-conformal coverage relies on exchangeability between calibration and evaluation samples and may deviate under regime shifts or unseen issuers."}
        </div>
      </div>

      {/* Active Bond Intervals & Bootstrap Distribution */}
      {!report ? (
        <div className="flex items-center justify-between rounded-xl border border-dashed border-slate-800 bg-[#0c1424]/70 p-5 text-xs text-slate-300">
          <div className="flex items-center gap-2.5">
            <AlertCircle className="h-4 w-4 text-amber-400" />
            <span>
              Submit a bond on the Valuation Desk to inspect bond-specific 80/90/95% prediction
              intervals and bootstrap ensemble quantiles alongside global calibration diagnostics.
            </span>
          </div>
          <button
            type="button"
            onClick={() => onNavigate("valuation")}
            className="inline-flex items-center gap-1 rounded-md border border-teal-500/40 bg-teal-500/10 px-3 py-1.5 font-medium text-teal-300 hover:bg-teal-500/20"
          >
            Valuation Desk <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      ) : (
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {/* Active Bond Spread Interval Visualization */}
          <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Prediction Interval Bounds ({report.instrument.instrument_id})
                </h2>
                <p className="text-xs text-slate-400">
                  Lower, point, and upper spread bounds (bps) across nominal levels
                </p>
              </div>
              <ReliabilityBadge status={report.reliability_status} />
            </div>

            {report.abstained ? (
              <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-4 text-xs text-rose-200">
                Valuation abstained; prediction intervals suppressed ({report.abstention_reasons[0]}).
              </div>
            ) : (
              <div className="h-60 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={intervalBarData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="level" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                    <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#070c17",
                        borderColor: "#334155",
                        color: "#f8fafc",
                        fontSize: "12px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Bar dataKey="lower_spread" name="Lower (bps)" fill="#0284c7" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="point_spread" name="Point (bps)" fill="#14b8a6" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="upper_spread" name="Upper (bps)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* Bootstrap Epistemic Distribution */}
          <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Bootstrap Ensemble Distribution
                </h2>
                <p className="text-xs text-slate-400">
                  {report.bootstrap_uncertainty
                    ? `${report.bootstrap_uncertainty.ensemble_size} resampled estimators · Mean ${report.bootstrap_uncertainty.ensemble_mean_spread_bps.toFixed(
                        2
                      )} bps · Std ${report.bootstrap_uncertainty.ensemble_std_spread_bps.toFixed(
                        2
                      )} bps`
                    : "Bootstrap diagnostics unavailable for early structural abstention"}
                </p>
              </div>
            </div>

            {bootstrapChartData.length > 0 ? (
              <>
                <div className="h-52 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={bootstrapChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="quantile" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <YAxis
                        stroke="#94a3b8"
                        tick={{ fontSize: 11 }}
                        domain={["auto", "auto"]}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#070c17",
                          borderColor: "#334155",
                          color: "#f8fafc",
                          fontSize: "12px",
                        }}
                      />
                      <Bar
                        dataKey="spread_bps"
                        name="Ensemble Quantile (bps)"
                        fill="#38bdf8"
                        radius={[4, 4, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="mt-2 text-[11px] text-slate-400">
                  {report.bootstrap_uncertainty?.epistemic_note}
                </p>
              </>
            ) : (
              <div className="text-xs text-slate-400">No bootstrap distribution available.</div>
            )}
          </div>
        </section>
      )}

      {/* Global Model Calibration Curve & Actual vs Predicted */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Calibration Curve */}
        <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
          <div className="mb-3">
            <h2 className="text-sm font-semibold text-slate-100">
              Conformal Calibration Curve (Nominal vs Observed Coverage)
            </h2>
            <p className="text-xs text-slate-400">
              Calibration sample size n={calDiag?.calibration_sample_size ?? "—"} (strictly disjoint
              from test regimes)
            </p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={calibrationCurveData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="nominal_pct"
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                  tickFormatter={(v: number) => `${v}%`}
                />
                <YAxis
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                  domain={[65, 100]}
                  tickFormatter={(v: number) => `${v}%`}
                />
                <Tooltip
                  formatter={(v: number) => `${v}%`}
                  labelFormatter={(l: number) => `Nominal: ${l}%`}
                  contentStyle={{
                    backgroundColor: "#070c17",
                    borderColor: "#334155",
                    color: "#f8fafc",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Line
                  type="linear"
                  dataKey="ideal"
                  name="Ideal (y=x)"
                  stroke="#64748b"
                  strokeDasharray="5 5"
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="iid_test"
                  name="IID Test"
                  stroke="#14b8a6"
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="future_time_seen_issuers"
                  name="Future Time"
                  stroke="#38bdf8"
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="unseen_issuers"
                  name="Unseen Issuers"
                  stroke="#f43f5e"
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="simulated_stress_periods"
                  name="Stress Periods"
                  stroke="#f59e0b"
                  strokeWidth={2}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Actual vs Predicted */}
        <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
          <div className="mb-3">
            <h2 className="text-sm font-semibold text-slate-100">
              Actual vs Predicted Spread (Holdout Test Sample)
            </h2>
            <p className="text-xs text-slate-400">
              Out-of-sample XGBoost predictions vs ground-truth spreads ({scatterData.length} bonds)
            </p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  type="number"
                  dataKey="actual"
                  name="Actual Spread"
                  unit=" bps"
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  dataKey="predicted"
                  name="Predicted Spread"
                  unit=" bps"
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  contentStyle={{
                    backgroundColor: "#070c17",
                    borderColor: "#334155",
                    color: "#f8fafc",
                    fontSize: "12px",
                  }}
                />
                <ReferenceLine
                  segment={[
                    { x: 50, y: 50 },
                    { x: 1000, y: 1000 },
                  ]}
                  stroke="#64748b"
                  strokeDasharray="4 4"
                />
                <Scatter name="Test Bonds" data={scatterData} fill="#14b8a6" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Interval Coverage & Width Analysis Table */}
      <section className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Empirical Coverage &amp; Interval Width Analysis
            </h2>
            <p className="text-xs text-slate-400">
              Nominal vs observed empirical coverage, coverage error, width, and Winkler score
            </p>
          </div>
          <div className="flex flex-wrap gap-1 rounded-lg border border-slate-800 bg-[#070c17] p-1">
            {regimeKeys.map((rk) => (
              <button
                key={rk}
                type="button"
                onClick={() => setSelectedRegime(rk)}
                className={`rounded px-2.5 py-1 text-[11px] font-medium transition ${
                  selectedRegime === rk
                    ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {REGIME_LABELS[rk] ?? rk}
              </button>
            ))}
          </div>
        </div>

        {activeRegimeData && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Level</th>
                  <th className="py-2 pr-4">Nominal Coverage</th>
                  <th className="py-2 pr-4">Observed Coverage</th>
                  <th className="py-2 pr-4">Coverage Error</th>
                  <th className="py-2 pr-4">Avg Width (bps)</th>
                  <th className="py-2">Winkler Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                {widthChartData.map((row) => {
                  const err = row.observed_cov_pct - row.nominal_cov_pct;
                  return (
                    <tr key={row.level}>
                      <td className="py-2.5 pr-4 font-semibold text-sky-300">{row.level}</td>
                      <td className="py-2.5 pr-4 text-slate-300">{row.nominal_cov_pct}%</td>
                      <td className="py-2.5 pr-4 text-teal-300">{row.observed_cov_pct}%</td>
                      <td
                        className={`py-2.5 pr-4 ${
                          err < -3 ? "text-rose-400" : "text-slate-200"
                        }`}
                      >
                        {err >= 0 ? "+" : ""}
                        {err.toFixed(2)}%
                      </td>
                      <td className="py-2.5 pr-4 text-slate-100">
                        {formatNumber(row.avg_width_bps, 2)} bps
                      </td>
                      <td className="py-2.5 text-slate-300">
                        {formatNumber(row.interval_score, 2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
