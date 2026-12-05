import { useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  Layers,
  Ruler,
  ShieldAlert,
  ShieldOff,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { MetricCard } from "../components/MetricCard";
import { ReliabilityBadge } from "../components/ReliabilityBadge";
import type { TerminalTab } from "../components/Header";
import type { DashboardAnalyticsResponse, HealthResponse } from "../types/domain";
import { formatNumber, formatTimestamp } from "../utils/format";

interface OverviewPageProps {
  analytics: DashboardAnalyticsResponse | null;
  health: HealthResponse | null;
  loading: boolean;
  error: string | null;
  onNavigate: (tab: TerminalTab) => void;
}

const RELIABILITY_COLORS: Record<string, string> = {
  HIGH: "#14b8a6",
  MEDIUM: "#f59e0b",
  LOW: "#f97316",
  ABSTAIN: "#f43f5e",
};

export function OverviewPage({
  analytics,
  health,
  loading,
  error,
  onNavigate,
}: OverviewPageProps) {
  const [selectedCurrency, setSelectedCurrency] = useState<"INR" | "USD" | "EUR">("INR");

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-[#0c1424] p-6 text-rose-200">
        <div className="font-semibold">Unable to Load Dashboard Telemetry</div>
        <p className="mt-1 text-xs text-rose-300">{error}</p>
      </div>
    );
  }

  if (loading && !analytics) {
    return (
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3 lg:grid-cols-6">
        {Array.from({ length: 6 }).map((_, idx) => (
          <div
            key={idx}
            className="h-28 animate-pulse rounded-xl border border-slate-800 bg-[#0c1424]"
          />
        ))}
      </div>
    );
  }

  if (!analytics) {
    return (
      <div className="rounded-xl border border-slate-800 bg-[#0c1424] p-6 text-xs text-slate-300">
        Telemetry is initializing. Click <strong>Sync Telemetry</strong> if data does not appear
        automatically.
      </div>
    );
  }

  const kpis = analytics.kpis;
  const curveData = analytics.yield_curves[selectedCurrency] ?? [];

  return (
    <div className="space-y-6">
      {/* Demo vs Live Data Banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#0c1424] px-4 py-3">
        <div className="flex items-center gap-2.5 text-xs">
          {analytics.is_demo_data ? (
            <>
              <span className="rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-amber-300">
                DEMO BASELINE DATA
              </span>
              <span className="text-slate-300">
                Displaying real model holdout &amp; synthetic market telemetry. Submit a bond on the
                Valuation Desk to record live valuations.
              </span>
            </>
          ) : (
            <>
              <span className="rounded border border-teal-500/40 bg-teal-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-teal-300">
                LIVE VALUATION TELEMETRY
              </span>
              <span className="text-slate-300">
                Source: <code className="text-teal-300">{analytics.telemetry_source}</code>
              </span>
            </>
          )}
        </div>
        <button
          type="button"
          onClick={() => onNavigate("valuation")}
          className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-sky-500 to-teal-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:brightness-110"
        >
          Open Valuation Desk
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* 6 Institutional KPIs */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        <MetricCard
          title="Bonds Evaluated"
          value={String(kpis.total_bonds_evaluated)}
          subtitle={analytics.is_demo_data ? "Demo evaluation sample" : "Executed valuations"}
          accent="sky"
          icon={<Layers className="h-4 w-4" />}
        />
        <MetricCard
          title="Successful"
          value={String(kpis.successful_valuations)}
          subtitle="Non-abstained valuations"
          accent="teal"
          icon={<CheckCircle2 className="h-4 w-4" />}
        />
        <MetricCard
          title="Low Reliability"
          value={String(kpis.low_reliability_valuations)}
          subtitle="OOD / stale / illiquid warnings"
          accent="amber"
          icon={<ShieldAlert className="h-4 w-4" />}
        />
        <MetricCard
          title="Abstained"
          value={String(kpis.abstained_valuations)}
          subtitle="Refused under policy"
          accent="rose"
          icon={<ShieldOff className="h-4 w-4" />}
        />
        <MetricCard
          title="Avg 90% Width"
          value={`${formatNumber(kpis.avg_interval_width_90_bps, 1)} bps`}
          subtitle="Conformal spread interval"
          accent="sky"
          icon={<Ruler className="h-4 w-4" />}
        />
        <MetricCard
          title="Latest Market Data"
          value={analytics.yield_curve_as_of_date}
          subtitle={
            analytics.is_demo_data
              ? "Synthetic demo snapshot (not live feed)"
              : formatTimestamp(kpis.latest_market_data_timestamp)
          }
          accent="teal"
          icon={<Clock className="h-4 w-4" />}
        />
      </section>

      {/* 4 Core Charts */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* 1. Bond Valuation Trends */}
        <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Bond Valuation Spread Trends
              </h2>
              <p className="text-xs text-slate-400">
                {analytics.is_demo_data
                  ? "Demo holdout sample predicted spreads (bps)"
                  : "Recent live orchestrated bond spread estimates (bps)"}
              </p>
            </div>
            <span className="font-mono text-[11px] text-teal-300">bps</span>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={analytics.valuation_trends}>
                <defs>
                  <linearGradient id="spreadGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#14b8a6" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#14b8a6" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="label"
                  stroke="#64748b"
                  tick={{ fontSize: 10 }}
                  interval="preserveStartEnd"
                />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#070c17",
                    borderColor: "#334155",
                    color: "#f8fafc",
                    fontSize: "12px",
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="spread_bps"
                  name="Spread (bps)"
                  stroke="#14b8a6"
                  strokeWidth={2}
                  fill="url(#spreadGrad)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* 2. Market Yield Curve */}
        <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Benchmark Market Yield Curve
              </h2>
              <p className="text-xs text-slate-400">
                Continuous zero-rate term structure as of {analytics.yield_curve_as_of_date}
              </p>
            </div>
            <div className="flex gap-1 rounded-md border border-slate-800 bg-[#070c17] p-0.5">
              {(["INR", "USD", "EUR"] as const).map((ccy) => (
                <button
                  key={ccy}
                  type="button"
                  onClick={() => setSelectedCurrency(ccy)}
                  className={`rounded px-2 py-0.5 font-mono text-[11px] font-medium transition ${
                    selectedCurrency === ccy
                      ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {ccy}
                </button>
              ))}
            </div>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curveData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="tenor_years"
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  tickFormatter={(v: number) => `${v}Y`}
                />
                <YAxis
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  domain={["auto", "auto"]}
                  tickFormatter={(v: number) => `${v.toFixed(2)}%`}
                />
                <Tooltip
                  formatter={(value: number) => [`${value.toFixed(3)}%`, "Zero Rate"]}
                  labelFormatter={(label: number) => `Tenor: ${label}Y`}
                  contentStyle={{
                    backgroundColor: "#070c17",
                    borderColor: "#334155",
                    color: "#f8fafc",
                    fontSize: "12px",
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="rate_pct"
                  stroke="#38bdf8"
                  strokeWidth={2.5}
                  dot={{ r: 3.5, fill: "#38bdf8" }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* 3. Credit Spread Distribution */}
        <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Credit Spread Distribution (Synthetic Universe)
              </h2>
              <p className="text-xs text-slate-400">
                10,500 synthetic bond observations across credit spread buckets
              </p>
            </div>
            <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-slate-300">
              DEMO UNIVERSE
            </span>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={analytics.credit_spread_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="bucket_bps"
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#070c17",
                    borderColor: "#334155",
                    color: "#f8fafc",
                    fontSize: "12px",
                  }}
                />
                <Bar
                  dataKey="count"
                  name="Observations"
                  fill="#38bdf8"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* 4. Reliability Status Distribution */}
        <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Reliability Status Distribution
              </h2>
              <p className="text-xs text-slate-400">
                Breakdown across HIGH, MEDIUM, LOW, and ABSTAIN policy grades
              </p>
            </div>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={analytics.reliability_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="status" stroke="#64748b" tick={{ fontSize: 11 }} />
                <YAxis allowDecimals={false} stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#070c17",
                    borderColor: "#334155",
                    color: "#f8fafc",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="count" name="Valuations" radius={[4, 4, 0, 0]}>
                  {analytics.reliability_distribution.map((entry) => (
                    <Cell
                      key={entry.status}
                      fill={RELIABILITY_COLORS[entry.status] ?? "#38bdf8"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Recent Runs or Engine Status Strip */}
      {analytics.recent_runs.length > 0 && (
        <section className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-100">
            Recent Valuations ({analytics.recent_runs.length})
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Instrument</th>
                  <th className="py-2 pr-4">Valuation Date</th>
                  <th className="py-2 pr-4">Clean Price</th>
                  <th className="py-2 pr-4">Spread (bps)</th>
                  <th className="py-2 pr-4">90% Width</th>
                  <th className="py-2">Reliability</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                {analytics.recent_runs.map((r) => (
                  <tr key={r.valuation_id} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-4 text-slate-100">{r.instrument_id}</td>
                    <td className="py-2 pr-4 text-slate-300">{r.valuation_date}</td>
                    <td className="py-2 pr-4 text-slate-100">
                      {r.clean_price !== null ? formatNumber(r.clean_price, 4) : "ABSTAINED"}
                    </td>
                    <td className="py-2 pr-4 text-teal-300">
                      {r.point_spread_bps !== null
                        ? `${formatNumber(r.point_spread_bps, 2)} bps`
                        : "—"}
                    </td>
                    <td className="py-2 pr-4 text-sky-300">
                      {r.interval_width_90_bps !== null
                        ? `${formatNumber(r.interval_width_90_bps, 2)} bps`
                        : "—"}
                    </td>
                    <td className="py-2">
                      <ReliabilityBadge status={r.reliability_status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {health && (
        <section className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-4">
          <div className="mb-3 flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-200">
              Modular Monolith Readiness ({health.modules.filter((m) => m.status === "ready").length}/
              {health.modules.length} Active)
            </span>
            <span className="font-mono text-[11px] text-slate-400">
              DB: {health.dependencies[0]?.status ?? "unknown"}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
            {health.modules.map((m) => (
              <div
                key={m.module_id}
                className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#070c17] px-2.5 py-2 text-[11px]"
              >
                <span className="truncate pr-2 text-slate-300" title={m.description}>
                  {m.module_id}. {m.name}
                </span>
                {m.status === "ready" ? (
                  <span className="h-2 w-2 shrink-0 rounded-full bg-teal-400" />
                ) : (
                  <AlertTriangle className="h-3 w-3 shrink-0 text-amber-400" />
                )}
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
