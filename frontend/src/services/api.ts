import type {
  BondSensitivityResponse,
  DashboardAnalyticsResponse,
  HealthResponse,
  OrchestratedValuationReport,
  OrchestrateValuationRequest,
} from "../types/domain";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";

async function requestJson<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      ...(options.headers ?? {}),
    },
  });

  if (!response.ok) {
    let message = `API returned HTTP ${response.status}`;
    try {
      const errBody = (await response.json()) as {
        message?: string;
        detail?: unknown;
      };
      if (errBody.message) {
        message = errBody.message;
      } else if (typeof errBody.detail === "string") {
        message = errBody.detail;
      } else if (Array.isArray(errBody.detail) && errBody.detail.length > 0) {
        const first = errBody.detail[0] as { msg?: string; loc?: unknown[] };
        const locStr = Array.isArray(first.loc) ? first.loc.join(".") : "";
        message = `${locStr ? `${locStr}: ` : ""}${first.msg ?? message}`;
      }
    } catch {
      // keep default HTTP status message
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export function fetchHealthStatus(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health", { method: "GET", signal });
}

export function fetchDashboardAnalytics(
  signal?: AbortSignal
): Promise<DashboardAnalyticsResponse> {
  return requestJson<DashboardAnalyticsResponse>("/analytics/dashboard", {
    method: "GET",
    signal,
  });
}

export function orchestrateBondValuation(
  payload: OrchestrateValuationRequest
): Promise<OrchestratedValuationReport> {
  return requestJson<OrchestratedValuationReport>("/valuations/orchestrate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function computeBondSensitivity(
  payload: OrchestrateValuationRequest,
  spreadBps: number
): Promise<BondSensitivityResponse> {
  return requestJson<BondSensitivityResponse>("/bonds/sensitivity", {
    method: "POST",
    body: JSON.stringify({
      pricing_request: {
        instrument: payload.instrument,
        settlement_date: payload.valuation_date,
        discount_mode: "YIELD_CURVE",
        yield_curve: payload.market_snapshot.benchmark_curve,
        spread_bps: spreadBps,
      },
      shock_bps_list: [-50, -25, 25, 50],
    }),
  });
}
