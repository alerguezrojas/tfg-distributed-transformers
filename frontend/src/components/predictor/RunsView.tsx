import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { Link } from "react-router-dom";
import { api, type RunPredictionRow, type RunRow } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { KIND_SHORT, defaultOn, errorSummary, fmtError, fmtPct, fmtShare, fmtSpan, gpusWithRuns, runLabel, runsOfGpu } from "../../lib/predictor";
import { runsTable, scatterOption } from "../../lib/predictorCharts";
import { useTheme } from "../../lib/theme";
import { useT } from "../../i18n";
import { cn } from "../../lib/utils";
import { ChartCard } from "../ChartCard";
import { DownloadCsvButton } from "../compare/ChartPanel";
import { HowToRead, queryStatus } from "../inside/common";
import { KpiStrip } from "../overview/KpiStrip";
import { EmptyState, Panel, Select, TD, TH } from "../ui/primitives";
import { Block, Field } from "./common";

/** The predictor against every real run of logs/, each with the setup it recorded. */
export function RunsView({ rows, gpu, on, onOn }: { rows: RunRow[]; gpu: string; on: string | null; onOn: (on: string) => void }) {
  const t = useT();
  const q = useQuery({
    queryKey: ["predictor-runs"],
    queryFn: api.runPredictions,
    refetchInterval: (query) => (query.state.data?.running ? 4000 : false),
  });
  return queryStatus(q, t("pred.r.what")) ?? (q.data && <Body data={q.data.rows} progress={q.data} rows={rows} gpu={gpu} on={on} onOn={onOn} />);
}

interface Progress {
  done: number;
  total: number;
  running: boolean;
}

function Body({ data, progress, rows, gpu, on, onOn }: { data: RunPredictionRow[]; progress: Progress; rows: RunRow[]; gpu: string; on: string | null; onOn: (on: string) => void }) {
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
  const summary = errorSummary(withError);
  const option = useMemo(() => scatterOption(withError, names, theme), [withError, names, theme]);
  const table = useMemo(() => runsTable(shown, names), [shown, names]);

  if (!data.length) {
    return <EmptyState>{progress.running ? t("pred.r.checkingN", { done: progress.done, total: progress.total }) : t("pred.r.none")}</EmptyState>;
  }
  return (
    <div className="flex flex-col gap-8">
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

      {summary && (
        <KpiStrip
          label={t("pred.r.errLabel")}
          items={[
            { label: t("pred.r.median"), value: fmtPct(summary.median), note: chosen === "all" ? t("pred.r.overAll", { n: summary.n }) : t("pred.r.overOn", { n: summary.n, gpu: chosen }) },
            { label: t("pred.r.within"), value: fmtShare(summary.within), note: t("pred.r.ofRuns") },
            { label: t("pred.r.bias"), value: fmtError(summary.bias), note: summary.bias > 0 ? t("pred.r.slower") : t("pred.r.faster") },
          ]}
        />
      )}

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

      <Block title={t("pred.r.byRun")} note={t("pred.r.byRunNote")}>
        <Panel className="overflow-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">{t("pred.r.caption")}</caption>
            <thead>
              <tr>
                {[t("pred.r.hRun"), t("pred.r.hGpus"), t("pred.r.hPredicted"), t("pred.r.hMeasured"), t("pred.r.hError"), t("pred.r.hKind"), t("pred.r.hNotes")].map((h, i) => (
                  <th key={h} scope="col" className={cn(TH, i === 0 && "pl-6", (i === 2 || i === 3 || i === 4) && "text-right", i === 6 && "pr-6")}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {shown.map((r) => (
                <tr key={r.run_id} className={cn("group hover:bg-surface-2", r.error_pct == null && "text-ink-2")}>
                  <td className={cn(TD, "max-w-[360px] pl-6")}>
                    <Link to={`/runs/${encodeURIComponent(r.run_id)}`} className="text-accent [overflow-wrap:anywhere]">
                      {names.get(r.run_id) ?? r.run_id}
                    </Link>
                  </td>
                  <td className={cn(TD, "whitespace-nowrap")}>{r.gpu ? `${r.n_gpus ?? "?"} x ${r.gpu}` : "-"}</td>
                  <td className={cn(TD, "text-right whitespace-nowrap tabular-nums")}>{r.predicted_s != null ? fmtSpan(r.predicted_s) : "-"}</td>
                  <td className={cn(TD, "text-right whitespace-nowrap tabular-nums")}>{r.measured_s != null ? fmtSpan(r.measured_s) : "-"}</td>
                  <td className={cn(TD, "text-right font-semibold whitespace-nowrap tabular-nums")}>{fmtError(r.error_pct)}</td>
                  <td className={cn(TD, "whitespace-nowrap")}>{kindText(r.kind)}</td>
                  <td className={cn(TD, "max-w-[320px] pr-6 text-ink-2")}>{[r.skipped, ...r.notes].filter(Boolean).join("; ") || r.throughput}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
        <div>
          <DownloadCsvButton filename="predictor_against_runs.csv" data={table} />
        </div>
      </Block>

      <HowToRead>
        {t("pred.r.howto")}
      </HowToRead>
    </div>
  );
}
