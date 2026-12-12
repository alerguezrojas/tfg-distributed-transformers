import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { useSearchParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { Answer } from "../components/predictor/Answer";
import { BenchmarkView } from "../components/predictor/BenchmarkView";
import { FormulasView } from "../components/predictor/FormulasView";
import { PredictorForm } from "../components/predictor/PredictorForm";
import { QualityView } from "../components/predictor/QualityView";
import { RunsView } from "../components/predictor/RunsView";
import { ScalingView } from "../components/predictor/ScalingView";
import { PageTitle, Segmented } from "../components/ui/primitives";
import { useT } from "../i18n";
import { api, type PredictorOptions, type PredictorParams } from "../lib/api";
import { VIEWS, matchingRuns, parsePredictor, predictorSearch, resolveParams, type ViewKey } from "../lib/predictor";

/** "What would this training cost?": the answer for a configuration at the top and, behind one
 * control, the formulas, the predictor's record against measurements, the scaling, the benchmark
 * reports and the real runs. The whole state is in the address. */
export function PredictorPage() {
  const t = useT();
  const options = useQuery({ queryKey: ["predictor-options"], queryFn: api.predictorOptions, staleTime: 300_000 });
  return (
    <Page className="flex flex-col gap-8">
      <header className="flex flex-col gap-1.5">
        <PageTitle>{t("pred.title")}</PageTitle>
        <p className="m-0 max-w-2xl text-base text-ink-2">
          {t("pred.lead")}
        </p>
      </header>
      {options.isPending && <p className="text-ink-2">{t("pred.loading")}</p>}
      {options.error && <Notice>{t("pred.loadError", { message: options.error.message })}</Notice>}
      {options.data && <Predictor options={options.data} />}
    </Page>
  );
}

function Predictor({ options }: { options: PredictorOptions }) {
  const t = useT();
  const [search, setSearch] = useSearchParams();
  const url = useMemo(() => parsePredictor(search), [search]);
  const params = useMemo(() => resolveParams(url.params, options.defaults), [url.params, options.defaults]);
  const go = (next: PredictorParams, extra: { view?: ViewKey; bench?: string | null; on?: string | null } = {}) =>
    setSearch(new URLSearchParams(predictorSearch(next, extra, search)), { replace: true });

  const estimate = useQuery({
    queryKey: ["predictor-estimate", params],
    queryFn: () => api.estimate(params),
    placeholderData: keepPreviousData,
    // The first pass over the real runs keeps going in the server: its record fills in by itself.
    refetchInterval: (q) => (q.state.data?.trust.running ? 4000 : false),
  });
  const runs = useQuery({ queryKey: ["runs"], queryFn: api.runs });
  const preds = useQuery({ queryKey: ["predictor-runs"], queryFn: api.runPredictions, enabled: !!estimate.data, refetchInterval: (q) => (q.state.data?.running ? 4000 : false) });
  const same = useMemo(() => (runs.data && preds.data ? matchingRuns(runs.data, preds.data.rows, params) : []), [runs.data, preds.data, params]);
  const view = estimate.data;

  return (
    <>
      <PredictorForm options={options} params={params} onChange={(p) => go(p)} />
      {estimate.error && <Notice>{estimate.error.message}</Notice>}
      {!view && estimate.isPending && <p className="text-ink-2">{t("pred.working")}</p>}
      {view && !estimate.error && <Answer view={view} runs={same} />}
      {view && !estimate.error && (
        <div className="flex flex-col gap-8">
          <Segmented label={t("pred.viewLabel")} options={VIEWS.map((v) => ({ value: v.value, label: t(v.label) }))} value={url.view} onChange={(v) => go(params, { view: v })} className="self-start" />
          {url.view === "formulas" && <FormulasView view={view} />}
          {url.view === "quality" && <QualityView params={params} />}
          {url.view === "scaling" && <ScalingView params={params} />}
          {url.view === "benchmark" && <BenchmarkView bench={url.bench} onBench={(id) => go(params, { bench: id })} />}
          {url.view === "runs" && <RunsView rows={runs.data ?? []} gpu={params.gpu} on={url.on} onOn={(on) => go(params, { on })} />}
        </div>
      )}
    </>
  );
}
