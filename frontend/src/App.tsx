import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Suspense, lazy } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { RunsPage } from "./pages/Runs";

// The Run page pulls in ECharts: it loads on demand, so the Runs table opens fast.
const RunPage = lazy(() => import("./pages/Run").then((m) => ({ default: m.RunPage })));

export function createQueryClient(): QueryClient {
  return new QueryClient({ defaultOptions: { queries: { staleTime: 10_000, refetchOnWindowFocus: false } } });
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Navigate to="/runs" replace />} />
        <Route path="runs" element={<RunsPage />} />
        <Route
          path="runs/:id"
          element={
            <Suspense fallback={<p className="text-muted-foreground">Loading...</p>}>
              <RunPage />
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
