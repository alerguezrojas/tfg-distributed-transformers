import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { DownloadCsvButton } from "../components/compare/ChartPanel";
import {
  ClassF1Section,
  CurvesSection,
  EnergySection,
  MetricsSection,
  SpeedSection,
  type Ctx,
} from "../components/compare/CompareSections";
import { DatasetStrip } from "../components/compare/DatasetStrip";
import { DiffSection } from "../components/compare/DiffSection";
import { DuelSection } from "../components/compare/DuelSection";
import { FinalTable } from "../components/compare/FinalTable";
import { RunPicker } from "../components/compare/RunPicker";
import { SavedComparisons } from "../components/compare/SavedComparisons";
import { Check, EmptyState, PageTitle, Section, Segmented, Select } from "../components/ui/primitives";
import { api, type CompareView, type RunRow } from "../lib/api";
import {
  compareSearch,
  defaultDataset,
  defaultRuns,
  distinctNames,
  fillTemplate,
  parseCompare,
  referenceIndex,
  runNames,
  runsOfDataset,
  seriesNames,
  tableData,
  type CompareState,
} from "../lib/compare";
import { compareColors } from "../lib/compareCharts";
import { datasetName } from "../lib/names";
import { useT } from "../i18n";
import { useTheme } from "../lib/theme";

/** The id a run asked for has today. A run gets ``-<tag>`` after its timestamp when a copy of it shows
 * up, and loses it when the copy goes: without the exact id, the only run of that timestamp. */
function currentId(byId: Map<string, RunRow>, id: string): string | undefined {
  if (byId.has(id)) return id;
  const stamp = (x: string) => x.split("-")[0];
  const same = [...byId.keys()].filter((other) => stamp(other) === stamp(id));
  return same.length === 1 ? same[0] : undefined;
}

/** What the URL means once checked against the runs that exist: the dataset, and only runs of it. */
export function effectiveState(state: CompareState, rows: RunRow[]): CompareState {
  const byId = new Map(rows.map((r) => [r.id, r]));
  const now = (id: string | null) => (id === null ? null : (currentId(byId, id) ?? id));
  const asked = state.runs === null ? null : [...new Set(state.runs.map((id) => currentId(byId, id) ?? id))];
  const first = (asked ?? []).map((id) => byId.get(id)).find(Boolean);
  const dataset = rows.some((r) => r.dataset === state.dataset) ? state.dataset : (first?.dataset ?? defaultDataset(rows));
  const runs = asked === null ? defaultRuns(rows, dataset) : asked.filter((id) => byId.get(id)?.dataset === dataset);
  return { ...state, dataset, runs, ref: now(state.ref), baseline: now(state.baseline) };
}

export function ComparePage() {
  const [search] = useSearchParams();
  const navigate = useNavigate();
  const { dark } = useTheme();
  const t = useT();
  const rowsQ = useQuery({ queryKey: ["runs"], queryFn: api.runs });
  const rows = rowsQ.data;
  const state = useMemo(() => (rows ? effectiveState(parseCompare(search), rows) : null), [search, rows]);

  // The selection lives in the URL: write the defaults and drop what does not exist, so the address
  // always describes what is on screen.
  const raw = useMemo(() => parseCompare(search), [search]);
  const stale = state !== null && (raw.dataset !== state.dataset || (raw.runs ?? []).join() !== (state.runs ?? []).join() || raw.runs === null);
  useEffect(() => {
    if (state && stale) navigate({ search: compareSearch(state, search) }, { replace: true });
  }, [state, stale, search, navigate]);

  // Runs the address asked for that are not found: the rewrite above drops them, so they are kept to be
  // told, until the selection is another one.
  const [missing, setMissing] = useState({ selection: "", ids: "" });
  const selection = (state?.runs ?? []).join();
  const byId = new Map((rows ?? []).map((r) => [r.id, r]));
  const gone = rows ? (raw.runs ?? []).filter((id) => currentId(byId, id) === undefined).join(", ") : "";
  if (gone) {
    if (missing.selection !== selection || missing.ids !== gone) setMissing({ selection, ids: gone });
  } else if (state && missing.ids && missing.selection !== selection) {
    setMissing({ selection: "", ids: "" });
  }

  if (rowsQ.isPending) {
    return (
      <Page>
        <p className="text-ink-2">{t("cmp.loadingRuns")}</p>
      </Page>
    );
  }
  if (rowsQ.error || !rows || !state) {
    return (
      <Page>
        <p>{t("cmp.loadError", { message: rowsQ.error?.message })}</p>
      </Page>
    );
  }
  if (!rows.length) {
    return (
      <Page>
        <PageTitle>{t("cmp.title")}</PageTitle>
        <EmptyState>{t("cmp.noRuns")}</EmptyState>
      </Page>
    );
  }

  const update = (patch: Partial<CompareState>) =>
    navigate({ search: compareSearch({ ...state, ...patch }, search) }, { replace: true });
  return <Comparison state={state} rows={rows} update={update} dark={dark} missing={missing.selection === selection ? missing.ids : ""} />;
}

function Comparison({
  state,
  rows,
  update,
  dark,
  missing,
}: {
  state: CompareState;
  rows: RunRow[];
  update: (patch: Partial<CompareState>) => void;
  dark: boolean;
  /** Ids the address asked for that no run is found with. */
  missing: string;
}) {
  const t = useT();
  const ids = state.runs ?? [];
  const pool = useMemo(() => runsOfDataset(rows, state.dataset), [rows, state.dataset]);
  const q = useQuery({
    queryKey: ["compare", ids, state.aggregate],
    queryFn: () => api.compare(ids, state.aggregate),
    enabled: ids.length >= 2,
    placeholderData: keepPreviousData,
  });
  const view = ids.length >= 2 ? q.data : undefined;
  // Each chosen run wears the colour it has in the charts below; those averaged together share it.
  const colorOf = useMemo(() => {
    const colors = compareColors(dark);
    return new Map(view?.series.flatMap((s, i) => s.run_ids.map((id) => [id, colors[i % colors.length]!] as const)));
  }, [view, dark]);

  return (
    <Page className="flex flex-col gap-4">
      <header className="flex flex-col gap-5">
        <div className="flex flex-wrap items-baseline gap-x-4">
          <PageTitle>{t("cmp.title")}</PageTitle>
          <p className="m-0 text-base text-ink-2">
            {datasetName(state.dataset)}
            {view && t("cmp.rankedBy", { metric: view.metric_name })}
          </p>
        </div>
        <SavedComparisons current={ids.length >= 2 ? compareSearch(state) : null} />
        {missing && <p role="status" className="m-0 text-ui [overflow-wrap:anywhere]">{t("cmp.missingRuns", { ids: missing })}</p>}
        <DatasetStrip rows={rows} chosen={state.dataset} onChoose={(dataset) => update({ dataset, runs: defaultRuns(rows, dataset), ref: null, baseline: null })} />
        <RunPicker
          pool={pool}
          selected={ids}
          colorOf={colorOf}
          onChange={(runs) => update({ runs, baseline: null, ref: state.ref && runs.includes(state.ref) ? state.ref : null })}
        />
        <div className="flex flex-wrap items-center gap-x-5 gap-y-3 empty:hidden">
          {view?.can_aggregate && (
            <Segmented
              label={t("cmp.seedGroup")}
              options={[
                { value: "avg", label: t("cmp.avgSeeds") },
                { value: "each", label: t("cmp.eachRun") },
              ]}
              value={view.aggregated ? "avg" : "each"}
              onChange={(v) => update({ aggregate: v === "avg" })}
            />
          )}
          {view && <ReferencePicker view={view} state={state} update={update} />}
        </div>
      </header>

      {ids.length < 2 && <EmptyState>{t("cmp.selectTwo")}</EmptyState>}
      {ids.length >= 2 && q.isPending && <p className="text-ink-2">{t("cmp.comparing")}</p>}
      {ids.length >= 2 && q.error && !view && <EmptyState>{t("cmp.compareError", { message: q.error.message })}</EmptyState>}
      {view && <Results view={view} ids={ids} state={state} update={update} dark={dark} />}
    </Page>
  );
}

/** The reference run of the differences: one of the series, or none. */
function ReferencePicker({ view, state, update }: { view: CompareView; state: CompareState; update: (p: Partial<CompareState>) => void }) {
  const t = useT();
  const names = seriesNames(view);
  const at = referenceIndex(view, state.ref);
  return (
    <label className="flex items-center gap-2 text-ui text-ink-2">
      {t("cmp.reference")}
      <Select
        aria-label={t("cmp.referenceRun")}
        value={at == null ? "" : String(at)}
        onChange={(e) => update({ ref: e.target.value === "" ? null : (view.series[Number(e.target.value)]?.run_ids[0] ?? null) })}
        className="max-w-72"
      >
        <option value="">{t("cmp.none")}</option>
        {names.map((n, i) => (
          <option key={n} value={i}>
            {n}
          </option>
        ))}
      </Select>
    </label>
  );
}

function Results({ view, ids, state, update, dark }: { view: CompareView; ids: string[]; state: CompareState; update: (p: Partial<CompareState>) => void; dark: boolean }) {
  const t = useT();
  const [hide, setHide] = useState(true);
  const names = useMemo(() => seriesNames(view), [view]);
  const distinct = useMemo(() => distinctNames(view), [view]);
  const runLabels = useMemo(() => runNames(view), [view]);
  const ctx: Ctx = {
    view,
    names,
    runNames: runLabels,
    colors: compareColors(dark),
    dark,
    ref: referenceIndex(view, state.ref),
  };
  const table = useMemo(() => tableData(view, names), [view, names]);
  const aggregated = view.series.filter((s) => s.n > 1).length;

  return (
    <>
      {view.headline && (
        <p className="m-0 max-w-[110ch] text-base">
          {fillTemplate(view.headline.template, distinct).map((f, i) =>
            f.name ? (
              <strong key={i} className="font-semibold">
                {f.text}
              </strong>
            ) : (
              <span key={i}>{f.text}</span>
            ),
          )}
        </p>
      )}

      <Section
        title={t("cmp.final.title")}
        description={t(view.test_metric_name !== view.metric_name ? "cmp.final.descDiff" : "cmp.final.descSame", {
          metric: view.metric_name,
          test: view.test_metric_name,
          tail: t("cmp.final.descTail"),
        })}
        actions={<Check label={t("cmp.final.hide")} checked={hide} onChange={(e) => setHide(e.target.checked)} />}
      >
        <div className="flex flex-col gap-3">
          <FinalTable view={view} names={names} hide={hide} />
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="m-0 text-ui text-ink-2">
              {aggregated > 0
                ? t(aggregated === 1 ? "cmp.final.seedsOne" : "cmp.final.seedsMany", { n: aggregated })
                : t("cmp.final.hiddenNote")}
            </p>
            <DownloadCsvButton filename="compare_final_values.csv" data={table} />
          </div>
        </div>
      </Section>

      <DiffSection view={view} names={runLabels} />

      <MetricsSection c={ctx} />
      <CurvesSection c={ctx} />
      <DuelSection c={ctx} ids={ids} />
      <SpeedSection c={ctx} ids={ids} baseline={ids.includes(state.baseline ?? "") ? state.baseline : null} onBaseline={(id) => update({ baseline: id })} />
      <EnergySection c={ctx} />
      <ClassF1Section c={ctx} />
    </>
  );
}
