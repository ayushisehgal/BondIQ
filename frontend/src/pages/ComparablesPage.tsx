import { ArrowRight, GitCompare } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { TerminalTab } from "../components/Header";
import type { OrchestratedValuationReport } from "../types/domain";
import { formatBps, formatNumber } from "../utils/format";

interface ComparablesPageProps {
  report: OrchestratedValuationReport | null;
  onNavigate: (tab: TerminalTab) => void;
}

export function ComparablesPage({ report, onNavigate }: ComparablesPageProps) {
  if (!report) {
    return (
      <div className="flex min-h-[340px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-[#0c1424]/70 p-8 text-center">
        <GitCompare className="h-9 w-9 text-sky-400/70" />
        <h2 className="mt-3 text-sm font-semibold text-slate-100">
          No Active Comparable Peer Analysis
        </h2>
        <p className="mt-1 max-w-md text-xs text-slate-400">
          Run a valuation on the Valuation Desk to retrieve eligible comparable securities, inverse
          distance weights, and feature-level selection explanations.
        </p>
        <button
          type="button"
          onClick={() => onNavigate("valuation")}
          className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-sky-500 to-teal-500 px-3.5 py-2 text-xs font-semibold text-slate-950"
        >
          Go to Valuation Desk <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>
    );
  }

  const peers = report.comparable_bonds;

  const contribChartData = peers.map((p) => ({
    instrument_id: p.instrument_id,
    rating: Number((p.feature_contributions.rating ?? 0).toFixed(4)),
    duration: Number((p.feature_contributions.duration ?? 0).toFixed(4)),
    ttm: Number((p.feature_contributions.time_to_maturity ?? 0).toFixed(4)),
    coupon: Number((p.feature_contributions.coupon ?? 0).toFixed(4)),
    sector: Number((p.feature_contributions.sector ?? 0).toFixed(4)),
    issuer: Number((p.feature_contributions.issuer ?? 0).toFixed(4)),
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            Selected Comparable Securities for{" "}
            <span className="font-mono text-teal-300">{report.instrument.instrument_id}</span>
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Hard-filtered on currency ({report.instrument.currency}), instrument type (
            {report.instrument.coupon_type}), seniority ({report.instrument.seniority}), maturity
            window, and observation freshness.
          </p>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#070c17] px-3.5 py-2 text-right">
          <div className="text-[10px] font-semibold uppercase text-slate-400">
            Inverse-Distance Anchor Spread
          </div>
          <div className="font-mono text-sm font-bold text-sky-300">
            {formatBps(report.comparable_baseline_spread_bps, 2)}
          </div>
        </div>
      </div>

      {peers.length === 0 ? (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-5 text-xs text-amber-200">
          Zero eligible comparable securities satisfied all hard filter constraints for this
          instrument.
        </div>
      ) : (
        <>
          {/* Comparable Table */}
          <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Bond ID</th>
                    <th className="py-2 pr-3">Issuer</th>
                    <th className="py-2 pr-3">Rating</th>
                    <th className="py-2 pr-3">Liquidity</th>
                    <th className="py-2 pr-3">Spread</th>
                    <th className="py-2 pr-3">Clean Price</th>
                    <th className="py-2 pr-3">Similarity</th>
                    <th className="py-2 pr-3">Weight</th>
                    <th className="py-2">Freshness</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                  {peers.map((peer) => (
                    <tr key={peer.instrument_id} className="hover:bg-slate-800/30">
                      <td className="whitespace-nowrap py-2.5 pr-3 font-semibold text-teal-300">
                        {peer.instrument_id}
                      </td>
                      <td className="py-2.5 pr-3 font-sans text-slate-200">{peer.issuer_name}</td>
                      <td className="whitespace-nowrap py-2.5 pr-3 text-slate-200">
                        {peer.credit_rating ?? "—"}
                      </td>
                      <td className="whitespace-nowrap py-2.5 pr-3 text-slate-300">
                        {peer.liquidity_tier ?? "—"}
                      </td>
                      <td className="whitespace-nowrap py-2.5 pr-3 text-sky-300">
                        {formatBps(peer.observed_spread_bps, 2)}
                      </td>
                      <td className="whitespace-nowrap py-2.5 pr-3 text-slate-100">
                        {formatNumber(peer.observed_clean_price, 4)}
                      </td>
                      <td className="whitespace-nowrap py-2.5 pr-3 text-teal-300">
                        {(peer.similarity_score * 100).toFixed(1)}% (d={peer.distance.toFixed(3)})
                      </td>
                      <td className="whitespace-nowrap py-2.5 pr-3 text-slate-200">
                        {(peer.weight * 100).toFixed(1)}%
                      </td>
                      <td className="whitespace-nowrap py-2.5 pr-2 text-slate-300">
                        {peer.trade_recency_days}d ago
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Selection Rationale: Feature Distance Contributions */}
          <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-5">
            <h3 className="text-sm font-semibold text-slate-100">
              Why These Comparables Were Selected (Weighted Distance Decomposition)
            </h3>
            <p className="mt-0.5 text-xs text-slate-400">
              Lower squared-distance contributions indicate closer match to target bond features.
              Zero values indicate exact match on that dimension.
            </p>
            <div className="mt-4 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={contribChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="instrument_id" stroke="#94a3b8" tick={{ fontSize: 11 }} />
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
                  <Bar dataKey="rating" stackId="a" name="Rating" fill="#14b8a6" />
                  <Bar dataKey="duration" stackId="a" name="Duration" fill="#38bdf8" />
                  <Bar dataKey="ttm" stackId="a" name="TTM" fill="#818cf8" />
                  <Bar dataKey="coupon" stackId="a" name="Coupon" fill="#f59e0b" />
                  <Bar dataKey="sector" stackId="a" name="Sector" fill="#fb7185" />
                  <Bar dataKey="issuer" stackId="a" name="Issuer" fill="#64748b" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
