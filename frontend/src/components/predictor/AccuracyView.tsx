import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, type PredictorParams, type QualityView as Quality, type RunPredictionRow, type RunRow } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { KIND_SHORT, defaultOn, fmtError, fmtPct, fmtShare, fmtSpan, gpusWithRuns, runLabel, runsOfGpu } from "../../lib/predictor";
import { runsTable, scatterOption } from "../../lib/predictorCharts";
import { isFolded, visibleRows } from "../../lib/rows";
import { useTheme } from "../../lib/theme";
import { useT } from "../../i18n";
import { cn } from "../../lib/utils";
import { ChartCard } from "../ChartCard";
import { DownloadCsvButton } from "../compare/ChartPanel";
import { HowToRead, queryStatus } from "../inside/common";
import { EmptyState, Select, ShowAllButton, TD, TH } from "../ui/primitives";
import { Block, Field } from "./common";

/** Runs listed before the button that shows the rest. */
const FOLD_AT = 12;

/** How far the predictor has been from the runs that measured an epoch: the error by GPU, with the
 * runs that set a constant (calibration) apart from the ones it never saw (validation), and under it
 * the runs of one machine, each with the setup it recorded. */
export function AccuracyView({ params, rows, on, onOn }: { params: PredictorParams; rows: RunRow[]; on: string | null; onOn: (on: string) => void }) {
  const t = useT();
  const quality = useQuery({
    queryKey: ["predictor-quality", params],
    queryFn: () => api.predictorQuality(params),
    placeholderData: keepPreviousData,
    refetchInterval: (query) => (query.state.data?.running ? 4000 : false),
  });
  const runs = useQuery({
    queryKey: ["predictor-runs"],
    queryFn: api.runPredictions,
    refetchInterval: (query) => (query.state.data?.running ? 4000 : false),
  });
  return (
    <>
      {queryStatus(quality, t("pred.q.what")) ?? (quality.data && <ErrorByGpu q={quality.data} />)}
      {queryStatus(runs, t("pred.r.what")) ?? (runs.data && <Runs data={runs.data.rows} progress={runs.data} rows={rows} gpu={params.gpu} on={on} onOn={onOn} />)}
    </>
  );
}

function ErrorByGpu({ q }: { q: Quality }) {
  const t = useT();
  return (
    <Block
      first
      title={t("pred.q.errTitle")}
      note={q.running ? `${t("pred.q.errNote")} ${t("pred.q.errRunning", { done: q.done, total: q.total })}` : t("pred.q.errNote")}
    >
      {q.groups.length === 0 ? (
        <EmptyState>{q.running ? t("pred.q.checking") : t("pred.q.noData")}</EmptyState>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">{t("pred.q.errCaption")}</caption>
            <thead>
              <tr>
                {[t("pred.q.hGpu"), t("pred.q.hKind"), t("pred.q.hRuns"), t("pred.q.hMedian"), t("pred.q.hBias"), t("pred.q.hWithin")].map((h, i) => (
                  <th key={h} scope="col" className={cn(TH, i === 0 && "pl-0", i > 1 && "text-right", i === 5 && "pr-0")}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {q.groups.map((g) => (
                <tr key={`${g.gpu}|${g.kind}`} className="group hover:bg-surface-2">
                  <td className={cn(TD, "pl-0 whitespace-nowrap")}>{g.gpu}</td>
                  <td className={cn(TD, "whitespace-nowrap")}>{t(g.kind.startsWith("calibration") ? "pred.kind.calibration" : "pred.kind.validation")}</td>
                  <td className={cn(TD, "text-right tabular-nums")}>{g.n}</td>
                  <td className={cn(TD, "text-right font-semibold tabular-nums")}>{fmtPct(g.median_abs_pct)}</td>
                  <td className={cn(TD, "text-right tabular-nums")}>{fmtError(g.mean_signed_pct)}</td>
                  <td className={cn(TD, "pr-0 text-right tabular-nums")}>{fmtShare(g.within_pct)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Block>
  );
}

interface Progress {
  done: number;
  total: number;
  running: boolean;
}

function Runs({ data, progress, rows, gpu, on, onOn }: { data: RunPredictionRow[]; progress: Progress; rows: RunRow[]; gpu: string; on: string | null; onOn: (on: string) => void }) {
  const t = useT();
  const kindText = (kind: string) => {
    const key = KIND_SHORT[kind];
    return key ? t(key) : kind;
  };
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const names = useMemo(() => new Map(rows.map((r) => [r.id, runLabel(r)])), [rows]);
  const gpus = gpusWithRuns(data);
  const chosen = on && (on === "all" || gpus.includes(on)) ? on : defaultOn(data, gpu);
  const shown = useMemo(() => runsOfGpu(data, chosen), [data, chosen]);
  const withError = useMemo(() => shown.filter((r) => r.error_pct != null), [shown]);
  const [all, setAll] = useState(false);
  const option = useMemo(() => scatterOption(withError, names, theme), [withError, names, theme]);
  const table = useMemo(() => runsTable(shown, names), [shown, names]);

  if (!data.length) {
    return <EmptyState>{progress.running ? t("pred.r.checkingN", { done: progress.done, total: progress.total }) : t("pred.r.none")}</EmptyState>;
  }
  return (
    <Block title={t("pred.r.byRun")} note={t("pred.r.byRunNote")}>
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <Field label={t("pred.r.machine")}>
          <Select aria-label={t("pred.r.machine")} value={chosen} onChange={(e) => onOn(e.target.value)}>
            <option value="all">{t("pred.r.allGpus")}</option>
            {gpus.map((g) => (
              <option key={g} value={g}>
                {g}
              </option>
            ))}
          </Select>
        </Field>
        {progress.running && <p className="m-0 pb-2 text-ui text-ink-2">{t("pred.r.checking", { done: progress.done, total: progress.total })}</p>}
      </div>
      {chosen === "all" && <EmptyState>{t("pred.r.mixed")}</EmptyState>}

      {withError.length > 0 && (
        <ChartCard
          title={t("pred.r.chart")}
          note={t("pred.r.chartNote")}
          option={option}
          label={t("pred.r.chartLabel")}
          table={table}
          height={340}
        >
          <ul className="m-0 flex list-none gap-5 p-0 pt-2 text-ui" aria-label={t("cmp.legend")}>
            {[
              [t("pred.kind.validation"), theme.accent],
              [t("pred.kind.calibration"), theme.series[1] ?? theme.valLoss],
            ].map(([name, color]) => (
              <li key={name} className="flex items-center gap-2">
                <span aria-hidden className="inline-block size-2.5 rounded-full" style={{ background: color }} />
                {name}
              </li>
            ))}
          </ul>
        </ChartCard>
      )}

      <div className="flex flex-col gap-3">
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">{t("pred.r.caption")}</caption>
            <thead>
              <tr>
                {[t("pred.r.hRun"), t("pred.r.hGpus"), t("pred.r.hPredicted"), t("pred.r.hError"), t("pred.r.hBenchmark"), t("pred.r.hMeasured"), t("pred.r.hKind"), t("pred.r.hNotes")].map((h, i) => (
                  <th key={h} scope="col" className={cn(TH, i === 0 && "pl-0", i >= 2 && i <= 5 && "text-right", i === 7 && "pr-0")}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visibleRows(shown, all, FOLD_AT).map((r) => (
                <tr key={r.run_id} className={cn("group hover:bg-surface-2", r.error_pct == null && "text-ink-2")}>
                  <td className={cn(TD, "max-w-[360px] pl-0")}>
                    <Link to={`/runs/${encodeURIComponent(r.run_id)}#check`} className="text-accent [overflow-wrap:anywhere]">
                      {names.get(r.run_id) ?? r.run_id}
                    </Link>
                  </td>
                  <td className={cn(TD, "whitespace-nowrap")}>{r.gpu ? `${r.n_gpus ?? "?"} x ${r.gpu}` : "-"}</td>
                  <td className={cn(TD, "text-right whitespace-nowrap tabular-nums")}>{r.predicted_s != null ? fmtSpan(r.predicted_s) : "-"}</td>
                  <td className={cn(TD, "text-right font-semibold whitespace-nowrap tabular-nums")}>{fmtError(r.error_pct)}</td>
                  <td className={cn(TD, "text-right whitespace-nowrap tabular-nums")}>
                    {r.benchmark_s != null ? fmtSpan(r.benchmark_s) : "-"}
                    {r.benchmark_error_pct != null && <span className="pl-3 font-semibold">{fmtError(r.benchmark_error_pct)}</span>}
                  </td>
                  <td className={cn(TD, "text-right whitespace-nowrap tabular-nums")}>{r.measured_s != null ? fmtSpan(r.measured_s) : "-"}</td>
                  <td className={cn(TD, "whitespace-nowrap")}>{kindText(r.kind)}</td>
                  <td className={cn(TD, "max-w-[320px] pr-0 text-ink-2")}>
                    <Notes text={[r.skipped, ...r.notes].filter(Boolean).join("; ") || r.throughput} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {isFolded(shown.length, FOLD_AT) && <ShowAllButton expanded={all} total={shown.length} onToggle={() => setAll(!all)} />}
        </div>
        <div>
          <DownloadCsvButton filename="predictor_against_runs.csv" data={table} />
        </div>
      </div>
      <HowToRead>{t("pred.r.howto")}</HowToRead>
    </Block>
  );
}

/** One line of what the predictor assumed for a run; the rest opens in place. */
function Notes({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  if (text.length <= 60) return text;
  return (
    <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className={cn("w-full cursor-pointer text-left underline decoration-dotted decoration-1 underline-offset-4 hover:text-ink", !open && "truncate")}>
      {text}
    </button>
  );
}
