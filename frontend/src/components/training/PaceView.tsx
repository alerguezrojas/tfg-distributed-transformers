import { useMemo } from "react";
import type { TrainingPace } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { batchPaceTable, epochPaceTable, fmtShare, pickColumns } from "../../lib/training";
import { batchLines, epochBars, pacePerEpoch } from "../../lib/trainingCharts";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { KpiStrip, type Kpi } from "../overview/KpiStrip";
import { EmptyState, NoteList, type Tone } from "../ui/primitives";

// How the server's data-wait diagnosis reads as a note: only a real problem gets the warning icon.
const LEVEL: Record<string, Tone> = { bad: "warn", warn: "warn", ok: "info", none: "info" };

export function paceKpis(p: TrainingPace): Kpi[] {
  const k = p.kpis;
  const out: Kpi[] = [];
  const times = (p.epochs?.time_s ?? []).filter((v): v is number => v != null);
  if (times.length) {
    out.push({ label: "Mean epoch time", value: `${(times.reduce((a, b) => a + b, 0) / times.length).toFixed(1)} s`, note: `train and validation, ${times.length} epochs` });
  }
  if (k.mean_samples_per_s != null) out.push({ label: "Mean throughput", value: k.mean_samples_per_s.toLocaleString("en-GB", { maximumFractionDigits: k.mean_samples_per_s < 100 ? 1 : 0 }), note: "samples per second" });
  if (k.data_wait_frac != null) out.push({ label: "DataLoader wait", value: fmtShare(k.data_wait_frac), note: "of the training time" });
  if (k.median_step_ms != null) out.push({ label: "Median step", value: `${k.median_step_ms.toFixed(0)} ms`, note: k.p95_step_ms != null ? `95th percentile ${k.p95_step_ms.toFixed(0)} ms` : undefined });
  return out;
}

/** Pace: seconds and samples per second per epoch and, when the batch monitor was on, per batch. */
export function PaceView({ pace }: { pace: TrainingPace }) {
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const e = pace.epochs;
  const b = pace.batches;
  const seconds = useMemo(() => pacePerEpoch(pace, "time_s", theme), [pace, theme]);
  const rate = useMemo(() => pacePerEpoch(pace, "samples_per_s", theme), [pace, theme]);
  const wait = useMemo(
    () => epochBars(e?.epochs ?? [], (e?.data_wait_frac ?? []).map((v) => (v == null ? null : v * 100)), "DataLoader wait", (v) => `${v.toFixed(1)}%`, theme, "% of training time"),
    [e, theme],
  );
  const batchRate = useMemo(
    () => (b ? batchLines(b.progress, [{ name: "Samples/s", color: theme.accent, data: b.samples_per_s }], theme, { fmt: (v) => v.toFixed(1), unit: "samples/s" }) : null),
    [b, theme],
  );
  const batchTime = useMemo(
    () =>
      b
        ? batchLines(
            b.progress,
            [
              { name: "Step", color: theme.accent, data: b.step_time_s },
              { name: "DataLoader wait", color: theme.series[1] ?? theme.ink2, data: b.data_time_s },
            ],
            theme,
            { stacked: true, showLegend: true, unit: "seconds", fmt: (v) => `${(v * 1000).toFixed(0)} ms` },
          )
        : null,
    [b, theme],
  );
  const kpis = paceKpis(pace);
  const has = (xs: (number | null)[] | undefined) => !!xs?.some((v) => v != null);
  const perEpoch = epochPaceTable(pace);
  const perBatch = batchPaceTable(pace);

  return (
    <div className="flex flex-col gap-4">
      {pace.diagnosis && <NoteList items={[{ level: LEVEL[pace.diagnosis.level] ?? "info", text: pace.diagnosis.text }]} />}
      {kpis.length > 0 && <KpiStrip items={kpis} label="Pace of the run" />}
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
        {has(e?.time_s) && (
          <ChartCard title="Seconds per epoch" option={seconds} label="Seconds per epoch" height={240} table={pickColumns(perEpoch, [0, 1])} />
        )}
        {has(e?.samples_per_s) && (
          <ChartCard title="Samples per second, by epoch" option={rate} label="Samples per second by epoch" height={240} table={pickColumns(perEpoch, [0, 2])} />
        )}
        {has(e?.data_wait_frac) && (
          <ChartCard title="DataLoader wait, by epoch" note="Share of the training time" option={wait} label="DataLoader wait by epoch" height={240} table={pickColumns(perEpoch, [0, 3])} />
        )}
        {b && batchRate && (
          <ChartCard title="Samples per second, by batch" note={`${b.n_events.toLocaleString("en-GB")} batch events`} option={batchRate} label="Samples per second by batch" height={240} table={pickColumns(perBatch, [0, 1])} />
        )}
        {b && batchTime && (
          <ChartCard title="Time per batch" note="Step plus DataLoader wait, stacked" option={batchTime} label="Time per batch" height={240} table={pickColumns(perBatch, [0, 2, 3])} />
        )}
      </div>
      {!b && pace.batch_hint && <EmptyState command="--layers batch-monitor">{pace.batch_hint}</EmptyState>}
      <HowToRead>
        A high DataLoader wait means the run is limited by input, not by compute: more workers, a faster disk or
        caching the dataset help more than a faster GPU. The per-batch charts need the batch monitor.
      </HowToRead>
    </div>
  );
}
