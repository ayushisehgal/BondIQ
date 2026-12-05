import {
  AlertTriangle,
  CheckCircle2,
  ShieldAlert,
  ShieldOff,
} from "lucide-react";

import type { ReliabilityStatus } from "../types/domain";

interface ReliabilityBadgeProps {
  status: ReliabilityStatus;
  size?: "sm" | "lg";
}

const STYLES: Record<
  ReliabilityStatus,
  { label: string; classes: string; icon: JSX.Element }
> = {
  HIGH: {
    label: "HIGH RELIABILITY",
    classes:
      "border-teal-500/40 bg-teal-500/15 text-teal-300 shadow-[0_0_12px_rgba(20,184,166,0.12)]",
    icon: <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />,
  },
  MEDIUM: {
    label: "MEDIUM RELIABILITY",
    classes: "border-amber-500/40 bg-amber-500/15 text-amber-300",
    icon: <AlertTriangle className="h-3.5 w-3.5 shrink-0" />,
  },
  LOW: {
    label: "LOW RELIABILITY",
    classes: "border-orange-500/40 bg-orange-500/15 text-orange-300",
    icon: <ShieldAlert className="h-3.5 w-3.5 shrink-0" />,
  },
  ABSTAIN: {
    label: "ABSTAIN — REFUSED",
    classes: "border-rose-500/50 bg-rose-500/20 text-rose-200",
    icon: <ShieldOff className="h-3.5 w-3.5 shrink-0" />,
  },
};

export function ReliabilityBadge({
  status,
  size = "sm",
}: ReliabilityBadgeProps) {
  const cfg = STYLES[status];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border font-mono font-semibold tracking-wide ${
        size === "lg" ? "px-3 py-1.5 text-xs" : "px-2 py-0.5 text-[11px]"
      } ${cfg.classes}`}
    >
      {cfg.icon}
      {cfg.label}
    </span>
  );
}
