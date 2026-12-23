import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Suspense, lazy } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { t } from "./i18n";
import { RunsPage } from "./pages/Runs";

// The Run page pulls in ECharts: it loads on demand, so the Runs table opens fast.
const RunPage = lazy(() => import("./pages/Run").then((m) => ({ default: m.RunPage })));
const RunOverview = lazy(() => import("./pages/RunOverview").then((m) => ({ default: m.RunOverview })));
const ComparePage = lazy(() => import("./pages/Compare").then((m) => ({ default: m.ComparePage })));
const RunErrors = lazy(() => import("./pages/RunErrors").then((m) => ({ default: m.RunErrors })));
const PredictorPage = lazy(() => import("./pages/Predictor").then((m) => ({ default: m.PredictorPage })));
const DatasetsPage = lazy(() => import("./pages/Datasets").then((m) => ({ default: m.DatasetsPage })));
const DatasetPage = lazy(() => import("./pages/Dataset").then((m) => ({ default: m.DatasetPage })));
const ModelsPage = lazy(() => import("./pages/Models").then((m) => ({ default: m.ModelsPage })));
const ModelPage = lazy(() => import("./pages/Model").then((m) => ({ default: m.ModelPage })));
const DiskPage = lazy(() => import("./pages/Disk").then((m) => ({ default: m.DiskPage })));
const LaunchPage = lazy(() => import("./pages/Launch").then((m) => ({ default: m.LaunchPage })));
const LaunchJobPage = lazy(() => import("./pages/LaunchJob").then((m) => ({ default: m.LaunchJobPage })));
const RunTraining = lazy(() => import("./pages/RunTraining").then((m) => ({ default: m.RunTraining })));
const RunLog = lazy(() => import("./pages/RunLog").then((m) => ({ default: m.RunLog })));
const RunConsole = lazy(() => import("./pages/RunConsole").then((m) => ({ default: m.RunConsole })));
const LivePage = lazy(() => import("./pages/Live").then((m) => ({ default: m.LivePage })));
const RunInside = lazy(() => import("./pages/RunInside").then((m) => ({ default: m.RunInside })));

export function createQueryClient(): QueryClient {
  return new QueryClient({ defaultOptions: { queries: { staleTime: 10_000, refetchOnWindowFocus: false } } });
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        {/* Under the cover (Layout) is the list of runs itself. */}
        <Route index element={<RunsPage />} />
        <Route path="runs" element={<RunsPage />} />
        <Route
          path="runs/:id"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <RunPage />
            </Suspense>
          }
        >
          <Route
            index
            element={
              <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
                <RunOverview />
              </Suspense>
            }
          />
          <Route
            path="console"
            element={
              <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
                <RunConsole />
              </Suspense>
            }
          />
          <Route
            path="training"
            element={
              <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
                <RunTraining />
              </Suspense>
            }
          />
          <Route
            path="errors"
            element={
              <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
                <RunErrors />
              </Suspense>
            }
          />
          <Route
            path="inside"
            element={
              <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
                <RunInside />
              </Suspense>
            }
          />
          <Route
            path="log"
            element={
              <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
                <RunLog />
              </Suspense>
            }
          />
        </Route>
        <Route
          path="live"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <LivePage />
            </Suspense>
          }
        />
        <Route
          path="compare"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <ComparePage />
            </Suspense>
          }
        />
        <Route
          path="launch"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <LaunchPage />
            </Suspense>
          }
        />
        <Route
          path="launch/jobs/:id"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <LaunchJobPage />
            </Suspense>
          }
        />
        <Route
          path="predictor"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <PredictorPage />
            </Suspense>
          }
        />
        <Route
          path="datasets"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <DatasetsPage />
            </Suspense>
          }
        />
        <Route
          path="datasets/:name"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <DatasetPage />
            </Suspense>
          }
        />
        <Route
          path="models"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <ModelsPage />
            </Suspense>
          }
        />
        <Route
          path="models/:name"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <ModelPage />
            </Suspense>
          }
        />
        <Route
          path="disk"
          element={
            <Suspense fallback={<p className="px-6 py-8 text-ink-2">{t("common.loading")}</p>}>
              <DiskPage />
            </Suspense>
          }
        />
        <Route path="*" element={<Navigate to="/runs" replace />} />
      </Route>
    </Routes>
  );
}

export function Providers({ client, children }: { client: QueryClient; children: React.ReactNode }) {
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}
