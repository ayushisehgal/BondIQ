import {
  Activity,
  BarChart3,
  Calculator,
  GitCompare,
  LayoutDashboard,
  RefreshCw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

export type TerminalTab =
  | "overview"
  | "valuation"
  | "uncertainty"
  | "comparables"
  | "explainability";

interface HeaderProps {
  activeTab: TerminalTab;
  onSelectTab: (tab: TerminalTab) => void;
  modelVersion?: string | null;
  apiHealthy: boolean;
  loading: boolean;
  onRefresh: () => void;
  hasValuation: boolean;
}

const TABS: Array<{ id: TerminalTab; label: string; icon: JSX.Element }> = [
  {
    id: "overview",
    label: "Overview",
    icon: <LayoutDashboard className="h-3.5 w-3.5" />,
  },
  {
    id: "valuation",
    label: "Valuation Desk",
    icon: <Calculator className="h-3.5 w-3.5" />,
  },
  {
    id: "uncertainty",
    label: "Uncertainty & Calibration",
    icon: <BarChart3 className="h-3.5 w-3.5" />,
  },
  {
    id: "comparables",
    label: "Comparables",
    icon: <GitCompare className="h-3.5 w-3.5" />,
  },
  {
    id: "explainability",
    label: "Explainability",
    icon: <Sparkles className="h-3.5 w-3.5" />,
  },
];

export function Header({
  activeTab,
  onSelectTab,
  modelVersion,
  apiHealthy,
  loading,
  onRefresh,
  hasValuation,
}: HeaderProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-[#080f1d]/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-5 py-2.5 lg:flex-nowrap">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-teal-500/35 bg-teal-500/10 text-teal-300">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-base font-bold tracking-tight text-slate-50">
                BondIQ
              </span>
              <span className="rounded border border-sky-500/30 bg-sky-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-sky-300">
                Fixed Income Terminal
              </span>
              <span
                className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] ${
                  apiHealthy
                    ? "bg-teal-500/10 text-teal-300 ring-1 ring-teal-500/30"
                    : "bg-rose-500/10 text-rose-300 ring-1 ring-rose-500/30"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    apiHealthy ? "bg-teal-400" : "bg-rose-400"
                  }`}
                />
                {apiHealthy ? "ENGINE ONLINE" : "OFFLINE"}
              </span>
              {modelVersion && (
                <span className="hidden rounded bg-slate-800/80 px-2 py-0.5 font-mono text-[10px] text-slate-300 sm:inline">
                  {modelVersion}
                </span>
              )}
            </div>
            <p className="text-[11px] text-slate-400">
              Illiquid Fixed-Income Valuation, Comparable Analytics &amp; Conformal Uncertainty
            </p>
          </div>
        </div>

        <nav className="flex flex-wrap items-center gap-1 rounded-lg border border-slate-800 bg-[#050912] p-1">
          {TABS.map((tab) => {
            const active = activeTab === tab.id;
            const showDot =
              hasValuation &&
              (tab.id === "comparables" || tab.id === "explainability");
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onSelectTab(tab.id)}
                className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1.5 text-xs font-medium transition ${
                  active
                    ? "bg-gradient-to-r from-sky-500/20 to-teal-500/20 text-teal-200 ring-1 ring-teal-500/40"
                    : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                }`}
              >
                {tab.icon}
                {tab.label}
                {showDot && (
                  <span className="h-1.5 w-1.5 rounded-full bg-teal-400" />
                )}
              </button>
            );
          })}
        </nav>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-teal-500/40 hover:bg-slate-800 disabled:opacity-50"
        >
          {loading ? (
            <Activity className="h-3.5 w-3.5 animate-pulse text-teal-400" />
          ) : (
            <RefreshCw className="h-3.5 w-3.5 text-teal-400" />
          )}
          Sync Telemetry
        </button>
      </div>
    </header>
  );
}
