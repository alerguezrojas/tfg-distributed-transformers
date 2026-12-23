import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { useSearchParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { Answer } from "../components/predictor/Answer";
import { BenchmarkView } from "../components/predictor/BenchmarkView";
import { FormulasView } from "../components/predictor/FormulasView";
import { PredictorForm } from "../components/predictor/PredictorForm";
import { AccuracyView } from "../components/predictor/AccuracyView";
import { ExpectedView } from "../components/predictor/ExpectedView";
import { ScalingView } from "../components/predictor/ScalingView";
import { SettingsView } from "../components/predictor/SettingsView";
import { PageHead, Segmented } from "../components/ui/primitives";
import { useT } from "../i18n";
import { api, type PredictorOptions, type PredictorParams, type RunRow } from "../lib/api";
import { VIEWS, matchingRuns, parsePredictor, predictorSearch, resolveParams, type ViewKey } from "../lib/predictor";

/** "What would this training cost?" in tabs: the estimate of a configuration, the settings to choose
 * for a network and some GPUs, how far the
 * estimates have been from the runs that measured them, and the benchmark reports. The whole
 * state is in the address. */
export function PredictorPage() {
  const t = useT();
  const options = useQuery({ queryKey: ["predictor-options"], queryFn: api.predictorOptions, staleTime: 300_000 });
  return (
    <Page className="flex flex-col gap-6">
      <PageHead title={t("pred.title")} help={t("pred.lead")} />
      {options.isPending && <p className="text-ink-2">{t("pred.loading")}</p>}
      {options.error && <Notice>{t("pred.loadError", { message: options.error.message })}</Notice>}
      {options.data && <Predictor options={options.data} />}
    </Page>
  );
}

interface Extra {
  view?: ViewKey;
  bench?: string | null;
  on?: string | null;
  hours?: number | null;
}

function Predictor({ options }: { options: PredictorOptions }) {
  const t = useT();
  const [search, setSearch] = useSearchParams();
  const url = useMemo(() => parsePredictor(search), [search]);
  const params = useMemo(() => resolveParams(url.params, options.defaults), [url.params, options.defaults]);
  const go = (next: PredictorParams, extra: Extra = {}) => setSearch(new URLSearchParams(predictorSearch(next, extra, search)), { replace: true });
  const runs = useQuery({ queryKey: ["runs"], queryFn: api.runs });
  const rows = runs.data ?? NO_RUNS;
  return (
    <>
      <Segmented label={t("pred.viewLabel")} options={VIEWS.map((v) => ({ value: v.value, label: t(v.label) }))} value={url.view} onChange={(v) => go(params, { view: v })} look="tabs" className="self-start" />
      {url.view === "estimate" && <Estimate options={options} params={params} rows={rows} onChange={(p) => go(p)} />}
      {url.view === "settings" && <SettingsView options={options} params={params} hours={url.hours} onChange={go} />}
      {url.view === "accuracy" && <AccuracyView params={params} rows={rows} on={url.on} onOn={(on) => go(params, { on })} />}
      {url.view === "benchmark" && <BenchmarkView bench={url.bench} onBench={(id) => go(params, { bench: id })} />}
    </>
  );
}

const NO_RUNS: RunRow[] = [];

/** The form, the answer and what is behind it: scaling and cost, the F1 to expect and the formulas. */
function Estimate({ options, params, rows, onChange }: { options: PredictorOptions; params: PredictorParams; rows: RunRow[]; onChange: (p: PredictorParams) => void }) {
  const t = useT();
  const estimate = useQuery({
    queryKey: ["predictor-estimate", params],
    queryFn: () => api.estimate(params),
    placeholderData: keepPreviousData,
    // The first pass over the real runs keeps going in the server: its record fills in by itself.
    refetchInterval: (q) => (q.state.data?.trust.running ? 4000 : false),
  });
  const view = estimate.data;
  const preds = useQuery({ queryKey: ["predictor-runs"], queryFn: api.runPredictions, enabled: !!view, refetchInterval: (q) => (q.state.data?.running ? 4000 : false) });
  const same = useMemo(() => (preds.data ? matchingRuns(rows, preds.data.rows, params) : []), [rows, preds.data, params]);
  return (
    <>
      <PredictorForm options={options} params={params} onChange={onChange} />
      {estimate.error && <Notice>{estimate.error.message}</Notice>}
      {!view && estimate.isPending && <p className="text-ink-2">{t("pred.working")}</p>}
      {view && !estimate.error && (
        <>
          <Answer view={view} runs={same} />
          <ScalingView params={params} />
          <ExpectedView params={params} />
          <FormulasView view={view} />
        </>
      )}
    </>
  );
}
