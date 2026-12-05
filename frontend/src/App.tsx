import { useCallback, useEffect, useState } from "react";

import { ErrorBoundary } from "./components/ErrorBoundary";
import { Header, type TerminalTab } from "./components/Header";
import { ComparablesPage } from "./pages/ComparablesPage";
import { ExplainabilityPage } from "./pages/ExplainabilityPage";
import { OverviewPage } from "./pages/OverviewPage";
import { UncertaintyAnalysisPage } from "./pages/UncertaintyAnalysisPage";
import { ValuationWorkspacePage } from "./pages/ValuationWorkspacePage";
import {
  computeBondSensitivity,
  fetchDashboardAnalytics,
  fetchHealthStatus,
  orchestrateBondValuation,
} from "./services/api";
import type {
  BondSensitivityResponse,
  DashboardAnalyticsResponse,
  HealthResponse,
  OrchestratedValuationReport,
  OrchestrateValuationRequest,
} from "./types/domain";

export function App() {
  const [activeTab, setActiveTab] = useState<TerminalTab>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [analytics, setAnalytics] = useState<DashboardAnalyticsResponse | null>(
    null
  );
  const [telemetryLoading, setTelemetryLoading] = useState<boolean>(true);
  const [telemetryError, setTelemetryError] = useState<string | null>(null);

  const [report, setReport] = useState<OrchestratedValuationReport | null>(null);
  const [sensitivity, setSensitivity] = useState<BondSensitivityResponse | null>(
    null
  );
  const [valuationLoading, setValuationLoading] = useState<boolean>(false);
  const [valuationError, setValuationError] = useState<string | null>(null);

  const loadTelemetry = useCallback(async (signal?: AbortSignal) => {
    setTelemetryLoading(true);
    setTelemetryError(null);
    try {
      const [h, a] = await Promise.all([
        fetchHealthStatus(signal),
        fetchDashboardAnalytics(signal),
      ]);
      setHealth(h);
      setAnalytics(a);
    } catch (err: unknown) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setTelemetryError(
        err instanceof Error ? err.message : "Failed to fetch backend telemetry"
      );
    } finally {
      if (!signal?.aborted) {
        setTelemetryLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadTelemetry(controller.signal);
    return () => controller.abort();
  }, [loadTelemetry]);

  const handleSubmitValuation = useCallback(
    async (payload: OrchestrateValuationRequest) => {
      setValuationLoading(true);
      setValuationError(null);
      try {
        const res = await orchestrateBondValuation(payload);
        setReport(res);

        if (!res.abstained && res.point_spread_bps !== null) {
          try {
            const sens = await computeBondSensitivity(
              payload,
              res.point_spread_bps
            );
            setSensitivity(sens);
          } catch {
            setSensitivity(null);
          }
        } else {
          setSensitivity(null);
        }

        // Refresh dashboard KPIs so live valuation counts update immediately
        void loadTelemetry();
      } catch (err: unknown) {
        setValuationError(
          err instanceof Error ? err.message : "Valuation request failed"
        );
      } finally {
        setValuationLoading(false);
      }
    },
    [loadTelemetry]
  );

  return (
    <div className="min-h-screen bg-[#070c17] text-slate-100">
      <Header
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        modelVersion={analytics?.model_version}
        apiHealthy={health?.status === "ok"}
        loading={telemetryLoading}
        onRefresh={() => void loadTelemetry()}
        hasValuation={report !== null}
      />

      <main className="mx-auto max-w-[1440px] px-5 py-6">
        <ErrorBoundary>
          {activeTab === "overview" && (
            <OverviewPage
              analytics={analytics}
              health={health}
              loading={telemetryLoading}
              error={telemetryError}
              onNavigate={setActiveTab}
            />
          )}

          {activeTab === "valuation" && (
            <ValuationWorkspacePage
              analyticsCurves={analytics?.yield_curves ?? {}}
              curveAsOfDate={analytics?.yield_curve_as_of_date ?? "2026-06-10"}
              onSubmitValuation={handleSubmitValuation}
              loading={valuationLoading}
              apiError={valuationError}
              report={report}
              onNavigate={setActiveTab}
            />
          )}

          {activeTab === "uncertainty" && (
            <UncertaintyAnalysisPage
              analytics={analytics}
              report={report}
              onNavigate={setActiveTab}
            />
          )}

          {activeTab === "comparables" && (
            <ComparablesPage report={report} onNavigate={setActiveTab} />
          )}

          {activeTab === "explainability" && (
            <ExplainabilityPage
              analytics={analytics}
              report={report}
              sensitivity={sensitivity}
              onNavigate={setActiveTab}
            />
          )}
        </ErrorBoundary>
      </main>
    </div>
  );
}

export default App;
