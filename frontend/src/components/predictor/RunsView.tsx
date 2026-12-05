import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { Link } from "react-router-dom";
import { api, type RunPredictionRow, type RunRow } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { KIND_SHORT, defaultOn, errorSummary, fmtError, fmtPct, fmtShare, fmtSpan, gpusWithRuns, runLabel, runsOfGpu } from "../../lib/predictor";
import { runsTable, scatterOption } from "../../lib/predictorCharts";
import { useTheme } from "../../lib/theme";
import { cn } from "../../lib/utils";
import { ChartCard } from "../ChartCard";
import { DownloadCsvButton } from "../compare/ChartPanel";
import { HowToRead, queryStatus } from "../inside/common";
import { KpiStrip } from "../overview/KpiStrip";
import { EmptyState, Panel, Select, TD, TH } from "../ui/primitives";
import { Block, Field } from "./common";

/** The predictor against every real run of logs/, each with the setup it recorded. */
export function RunsView({ rows, gpu, on, onOn }: { rows: RunRow[]; gpu: string; on: string | null; onOn: (on: string) => void }) {
  const q = useQuery({
    queryKey: ["predictor-runs"],
    queryFn: api.runPredictions,
    refetchInterval: (query) => (query.state.data?.running ? 4000 : false),
  });
  return queryStatus(q, "the runs") ?? (q.data && <Body data={q.data.rows} progress={q.data} rows={rows} gpu={gpu} on={on} onOn={onOn} />);
}

interface Progress {
  done: number;
  total: number;
  running: boolean;
}

function Body({ data, progress, rows, gpu, on, onOn }: { data: RunPredictionRow[]; progress: Progress; rows: RunRow[]; gpu: string; on: string | null; onOn: (on: string) => void }) {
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
    return <EmptyState>{progress.running ? `Checking the runs against the predictor (${progress.done} of ${progress.total})...` : "There are no runs to set against the predictor."}</EmptyState>;
  }
  return (
    <div className="flex flex-col gap-8">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <Field label="Machine">
          <Select aria-label="Machine" value={chosen} onChange={(e) => onOn(e.target.value)}>
            <option value="all">All GPUs, mixed</option>
            {gpus.map((g) => (
              <option key={g} value={g}>
                {g}
              </option>
            ))}
          </Select>
        </Field>
        {progress.running && <p className="m-0 pb-2 text-ui text-ink-2">Checking the runs: {progress.done} of {progress.total}.</p>}
      </div>
      {chosen === "all" && <EmptyState>These runs come from different machines: their errors are not about one GPU. Choose a GPU to read them as one.</EmptyState>}

      {summary && (
        <KpiStrip
          label="Error of the predicted epoch time"
          items={[
            { label: "Median error", value: fmtPct(summary.median), note: `over ${summary.n} runs${chosen === "all" ? ", all GPUs" : ` on ${chosen}`}` },
            { label: "Within 20 %", value: fmtShare(summary.within), note: "of the runs" },
            { label: "Bias", value: fmtError(summary.bias), note: summary.bias > 0 ? "predicted slower than measured" : "predicted faster than measured" },
          ]}
        />
      )}

      {withError.length > 0 && (
        <ChartCard
          title="Predicted against measured epoch time"
          note="Each dot is a run. On the dashed line the prediction is exact."
          option={option}
          label="Predicted against measured epoch time of each run"
          table={table}
          height={340}
        >
          <ul className="m-0 flex list-none gap-5 p-0 pt-2 text-ui" aria-label="Series">
            {[
              ["Validation", theme.accent],
              ["Calibration", theme.series[1] ?? theme.valLoss],
            ].map(([name, color]) => (
              <li key={name} className="flex items-center gap-2">
                <span aria-hidden className="inline-block size-2.5 rounded-full" style={{ background: color }} />
                {name}
              </li>
            ))}
          </ul>
        </ChartCard>
      )}

      <Block title="Run by run" note="Each run is predicted from the setup it recorded: its manifest first, then the log. What a run does not record is not guessed, and the last column says what is missing.">
        <Panel className="overflow-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">Predicted and measured epoch time of every run</caption>
            <thead>
              <tr>
                {["Run", "GPUs", "Predicted", "Measured", "Error", "Kind", "Notes"].map((h, i) => (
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
                  <td className={cn(TD, "whitespace-nowrap")}>{KIND_SHORT[r.kind] ?? r.kind}</td>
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
        Predicted is the time of an epoch (training plus validation) for the run's own setup; measured is the median of its epochs without the first, which pays the warm-up. A positive error means the predictor was slower than the run. Calibration is the setup that set the MFU constant (one GPU, fp32, ViT-B on a T4); every other run is validation. Linear probes are left out: the predictor models full fine-tuning.
      </HowToRead>
    </div>
  );
}
