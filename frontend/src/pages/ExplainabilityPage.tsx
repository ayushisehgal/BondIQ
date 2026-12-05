import { AlertTriangle, ArrowRight, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { TerminalTab } from "../components/Header";
import type {
  BondSensitivityResponse,
  DashboardAnalyticsResponse,
  OrchestratedValuationReport,
} from "../types/domain";
import { formatBps, formatNumber } from "../utils/format";

interface ExplainabilityPageProps {
  analytics: DashboardAnalyticsResponse | null;
  report: OrchestratedValuationReport | null;
  sensitivity: BondSensitivityResponse | null;
  onNavigate: (tab: TerminalTab) => void;
}

export function ExplainabilityPage({
  analytics,
  report,
  sensitivity,
  onNavigate,
}: ExplainabilityPageProps) {
  const globalShap = (analytics?.global_shap_importance ?? []).slice(0, 12);

  const localShap = report?.explainability
    ? [
        ...report.explainability.factors_increasing_spread,
        ...report.explainability.factors_decreasing_spread,
      ].sort((a, b) => Math.abs(b.shap_value_bps) - Math.abs(a.shap_value_bps))
    : [];

  const spreadComponents =
    report && !report.abstained
      ? [
          {
            component: "Credit Spread (Aux)",
            bps: report.credit_spread_bps ?? 0,
            fill: "#38bdf8",
          },
          {
            component: "Liquidity Spread (Aux)",
            bps: report.liquidity_spread_bps ?? 0,
            fill: "#f59e0b",
          },
          {
            component: "Predicted Total",
            bps: report.point_spread_bps ?? 0,
            fill: "#14b8a6",
          },
          ...(report.comparable_baseline_spread_bps !== null
            ? [
                {
                  component: "Comparable Anchor",
                  bps: report.comparable_baseline_spread_bps,
                  fill: "#818cf8",
                },
              ]
            : []),
        ]
      : [];

  return (
    <div className="space-y-6">
      {/* Causality Disclaimer */}
      <div className="rounded-xl border border-slate-800 bg-[#0c1424] px-4 py-3 text-xs text-slate-300">
        <span className="font-semibold text-teal-300">Explainability Caveat: </span>
        {report?.explainability?.shap_causality_disclaimer ??
          analytics?.shap_causality_disclaimer ??
          "SHAP values represent associational model contributions relative to the training baseline and are not proof of causality."}
      </div>

      {/* Global + Local SHAP */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Global SHAP Importance */}
        <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
          <h2 className="text-sm font-semibold text-slate-100">
            Global SHAP Feature Importance (mean |SHAP| bps)
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Computed across validation sample on {analytics?.model_version ?? "active model"}
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={globalShap}
                layout="vertical"
                margin={{ left: 30, right: 16 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis
                  type="category"
                  dataKey="feature_name"
                  width={135}
                  stroke="#94a3b8"
                  tick={{ fontSize: 10 }}
                />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)} bps`, "Mean |SHAP|"]}
                  contentStyle={{
                    backgroundColor: "#070c17",
                    borderColor: "#334155",
                    color: "#f8fafc",
                    fontSize: "12px",
                  }}
                />
                <Bar
                  dataKey="mean_abs_shap_bps"
                  fill="#38bdf8"
                  radius={[0, 4, 4, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Local Valuation SHAP Contributions */}
        <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Individual Bond SHAP Contributions
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">
                {report
                  ? `Spread drivers for ${report.instrument.instrument_id} (+ widens spread, - tightens spread)`
                  : "Submit a bond on the Valuation Desk to inspect local attributions"}
              </p>
            </div>
          </div>

          {!report ? (
            <div className="mt-8 flex flex-col items-center justify-center text-center">
              <Sparkles className="h-8 w-8 text-teal-400/70" />
              <button
                type="button"
                onClick={() => onNavigate("valuation")}
                className="mt-3 inline-flex items-center gap-1 rounded-md border border-teal-500/40 bg-teal-500/10 px-3 py-1.5 text-xs font-medium text-teal-300"
              >
                Open Valuation Desk <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          ) : localShap.length === 0 ? (
            <p className="mt-6 text-xs text-slate-400">
              No local SHAP attributions available for this valuation.
            </p>
          ) : (
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={localShap}
                  layout="vertical"
                  margin={{ left: 30, right: 16 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis type="number" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <YAxis
                    type="category"
                    dataKey="feature_name"
                    width={135}
                    stroke="#94a3b8"
                    tick={{ fontSize: 10 }}
                  />
                  <ReferenceLine x={0} stroke="#64748b" />
                  <Tooltip
                    formatter={(v: number) => [
                      `${v >= 0 ? "+" : ""}${v.toFixed(2)} bps`,
                      "SHAP Contribution",
                    ]}
                    contentStyle={{
                      backgroundColor: "#070c17",
                      borderColor: "#334155",
                      color: "#f8fafc",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="shap_value_bps" radius={[0, 4, 4, 0]}>
                    {localShap.map((item) => (
                      <Cell
                        key={item.feature_name}
                        fill={item.shap_value_bps >= 0 ? "#fb7185" : "#14b8a6"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </section>

      {/* Spread Decomposition + Rate Sensitivity */}
      {report && !report.abstained && (
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {/* Credit vs Liquidity Spread Components */}
          <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
            <h2 className="text-sm font-semibold text-slate-100">
              Credit &amp; Liquidity Spread Components
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              {report.spread_decomposition_note}
            </p>
            <div className="mt-4 h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={spreadComponents}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="component" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                  <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <Tooltip
                    formatter={(v: number) => formatBps(v, 2)}
                    contentStyle={{
                      backgroundColor: "#070c17",
                      borderColor: "#334155",
                      color: "#f8fafc",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="bps" radius={[4, 4, 0, 0]}>
                    {spreadComponents.map((entry) => (
                      <Cell key={entry.component} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Valuation Sensitivity Table */}
          <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
            <h2 className="text-sm font-semibold text-slate-100">
              Parallel Rate-Shock Sensitivity (±25 / ±50 bps)
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Full deterministic repricing vs duration and duration+convexity approximations
            </p>

            {sensitivity ? (
              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                    <tr>
                      <th className="py-2 pr-3">Shock</th>
                      <th className="py-2 pr-3">Repriced Clean</th>
                      <th className="py-2 pr-3">Actual ΔP</th>
                      <th className="py-2 pr-3">Duration Est. ΔP</th>
                      <th className="py-2">Dur+Conv Est. ΔP</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                    {sensitivity.scenarios.map((sc) => (
                      <tr key={sc.shock_bps}>
                        <td className="py-2 pr-3 font-semibold text-sky-300">
                          {sc.shock_bps > 0 ? `+${sc.shock_bps}` : sc.shock_bps} bps
                        </td>
                        <td className="py-2 pr-3 text-slate-100">
                          {formatNumber(sc.repriced_clean_price, 4)}
                        </td>
                        <td className="py-2 pr-3 text-teal-300">
                          {formatNumber(sc.actual_price_change, 4)}
                        </td>
                        <td className="py-2 pr-3 text-slate-300">
                          {formatNumber(sc.duration_estimated_change, 4)}
                        </td>
                        <td className="py-2 text-slate-300">
                          {formatNumber(sc.duration_convexity_estimated_change, 4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="mt-6 text-xs text-slate-400">
                Sensitivity scenarios are computed automatically on Valuation Desk submission.
              </p>
            )}
          </div>
        </section>
      )}

      {/* Model & Data Quality Warnings */}
      {report && report.data_quality_warnings.length > 0 && (
        <section className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-5">
          <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-300">
            <AlertTriangle className="h-4 w-4" />
            Model &amp; Data Quality Warnings ({report.data_quality_warnings.length})
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-amber-100">
            {report.data_quality_warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
