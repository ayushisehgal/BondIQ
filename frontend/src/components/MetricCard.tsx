import type { ReactNode } from "react";

interface MetricCardProps {
  title: string;
  value: string;
  subtitle: string;
  icon: ReactNode;
  accent?: "teal" | "sky" | "amber" | "rose";
}

const ACCENT_MAP: Record<NonNullable<MetricCardProps["accent"]>, string> = {
  teal: "border-teal-500/25 bg-teal-500/10 text-teal-300",
  sky: "border-sky-500/25 bg-sky-500/10 text-sky-300",
  amber: "border-amber-500/25 bg-amber-500/10 text-amber-300",
  rose: "border-rose-500/25 bg-rose-500/10 text-rose-300",
};

export function MetricCard({
  title,
  value,
  subtitle,
  icon,
  accent = "sky",
}: MetricCardProps) {
  return (
    <div className="rounded-xl border border-slate-800/90 bg-[#0c1424] p-4 shadow-sm">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          {title}
        </span>
        <div className={`rounded-lg border p-1.5 ${ACCENT_MAP[accent]}`}>
          {icon}
        </div>
      </div>
      <div className="mt-2.5 font-mono text-2xl font-semibold tabular-nums text-slate-50">
        {value}
      </div>
      <p className="mt-1 text-[11px] leading-snug text-slate-400">{subtitle}</p>
    </div>
  );
}
