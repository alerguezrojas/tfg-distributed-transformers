// Logic of the Training tab (views, their availability, tables and CSV text). Pure: every number
// comes from the API, nothing is computed here that the server did not measure.
import type { RunDetail, SystemGpu, TrainingPace, TrainingSystem, TrainingView } from "./api";
import type { TableData as Table } from "../components/ValueTable";
import { t as tr } from "../i18n";
import type { MessageKey } from "../i18n/en";
import { fmtInt } from "./format";
import { NO_VALUE } from "./utils";

export type ViewKey = "curves" | "replay" | "pace" | "system";

export const VIEW_LABELS: Record<ViewKey, MessageKey> = { curves: "view.curves", replay: "view.replay", pace: "view.pace", system: "view.system" };

/** The sentence a view shows when the run has no data for it (the same ones as the Streamlit
 * tab, ``View.needs`` in src/web/tabs/run_view/progress.py, come from the server). */
export function needsOf(t: TrainingView, view: ViewKey): string {
  return view === "replay" ? tr("replay.needs") : t[view].needs;
}

export function availability(t: TrainingView): Record<ViewKey, boolean> {
  return { curves: t.curves.available, replay: t.curves.epochs.length > 1, pace: t.pace.available, system: t.system.available };
}

/** The views with data first, each group in its own order (the ones without go to the end). */
export function orderedViews(avail: Record<ViewKey, boolean>): ViewKey[] {
  const all: ViewKey[] = ["curves", "replay", "pace", "system"];
  return [...all.filter((v) => avail[v]), ...all.filter((v) => !avail[v])];
}

/** The view to show: the wanted one if it exists, else the first with data (else the first). */
export function chosenView(wanted: string | null, order: ViewKey[]): ViewKey {
  return order.find((v) => v === wanted) ?? order[0] ?? "curves";
}


const f4 = (v: number | null | undefined) => (v == null ? NO_VALUE : v.toFixed(4));
const f1 = (v: number | null | undefined) => (v == null ? NO_VALUE : v.toFixed(1));

/** '3:05' or '1:02:03': a clock from seconds since the first sample. */
export function fmtClock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

export function fmtRate(v: number | null | undefined): string {
  return v == null ? NO_VALUE : tr("pace.rate", { value: fmtInt(v, v < 100 ? 1 : 0) });
}

export function fmtShare(frac: number | null | undefined): string {
  return frac == null ? NO_VALUE : `${(frac * 100).toFixed(frac < 0.1 ? 1 : 0)}%`;
}

// -- Curves ------------------------------------------------------------------------------------

/** Loss per epoch. */
export function lossTable(d: RunDetail): Table {
  return {
    header: [tr("chart.epoch"), tr("chart.trainLoss"), tr("chart.valLoss")],
    rows: d.curves.map((c) => [String(c.epoch), f4(c.train_loss), f4(c.val_loss)]),
  };
}

/** The validation metrics of the epoch table: the main one first, as the server sends them. When
 * the run has no ``val_metrics`` (no epoch table) the main metric of ``curves`` is the only one. */
export function metricSeries(d: RunDetail): { label: string; values: (number | null)[]; main: boolean }[] {
  if (d.val_metrics.length === 0) {
    return d.curves.some((c) => c.val_metric != null)
      ? [{ label: d.metric_name, values: d.curves.map((c) => c.val_metric ?? null), main: true }]
      : [];
  }
  const mainAt = Math.max(0, d.val_metrics.findIndex((m) => m.label === d.metric_name));
  // A metric the run never measured (QWK without ordered classes) has its column, all empty: no line.
  return d.val_metrics
    .map((m, i) => ({ label: m.label, values: m.values, main: i === mainAt }))
    .filter((s) => s.main || s.values.some((v) => v != null));
}

export function metricsTable(d: RunDetail): Table {
  const series = metricSeries(d);
  return {
    header: [tr("chart.epoch"), ...series.map((s) => tr("kpi.validation", { metric: s.label }))],
    rows: d.curves.map((c, i) => [String(c.epoch), ...series.map((s) => f4(s.values[i]))]),
  };
}

export function lrTable(epochs: number[], lr: (number | null)[]): Table {
  return { header: [tr("chart.epoch"), tr("curves.lr")], rows: epochs.map((e, i) => [String(e), lr[i] == null ? NO_VALUE : String(lr[i])]) };
}

/** The test value of the main metric as a label for its reference line. */
export function testLabel(d: RunDetail): string | null {
  return d.run.test == null ? null : tr("curves.testLabel", { metric: d.metric_name, value: d.run.test.toFixed(3) });
}

// -- Pace ------------------------------------------------------------------------------------

export function epochPaceTable(p: TrainingPace): Table {
  const e = p.epochs;
  if (!e) return { header: [tr("chart.epoch")], rows: [] };
  return {
    header: [tr("chart.epoch"), tr("pace.seconds"), tr("pace.samplesPerS"), tr("pace.wait")],
    rows: e.epochs.map((n, i) => [String(n), f1(e.time_s[i]), f1(e.samples_per_s[i]), fmtShare(e.data_wait_frac[i])]),
  };
}

/** The columns ``cols`` of a table (the first is the x axis), for a chart that shows one of them. */
export function pickColumns(t: Table, cols: number[]): Table {
  return { header: cols.map((c) => t.header[c] ?? ""), rows: t.rows.map((r) => cols.map((c) => r[c] ?? "")) };
}

export function batchPaceTable(p: TrainingPace): Table {
  const b = p.batches;
  if (!b) return { header: [tr("chart.epoch")], rows: [] };
  return {
    header: [tr("pace.epochFractional"), tr("pace.samplesPerS"), tr("pace.stepTime"), tr("pace.waitSeconds")],
    rows: b.progress.map((x, i) => [x.toFixed(3), f1(b.samples_per_s[i]), f4(b.step_time_s[i]), f4(b.data_time_s[i])]),
  };
}

// -- System ------------------------------------------------------------------------------------

export type GpuField = "util_pct" | "mem_used_mb" | "power_w" | "temp_c";
export type HostField = "cpu_pct" | "ram_used_pct" | "proc_cpu_pct" | "proc_rss_mb";

export const GPU_CHARTS: { field: GpuField; title: MessageKey; unit: string }[] = [
  { field: "util_pct", title: "system.gpuUtil", unit: "%" },
  { field: "mem_used_mb", title: "system.gpuMem", unit: "MB" },
  { field: "power_w", title: "system.gpuPower", unit: "W" },
  { field: "temp_c", title: "system.gpuTemp", unit: "°C" },
];

/** ``unit`` is the symbol; ``unitKey``, the message of a unit that is words. */
export const HOST_CHARTS: { field: HostField; title: MessageKey; unit: string; unitKey?: MessageKey }[] = [
  { field: "cpu_pct", title: "system.cpu", unit: "%" },
  { field: "ram_used_pct", title: "system.ram", unit: "%" },
  { field: "proc_cpu_pct", title: "system.procCpu", unit: "%", unitKey: "system.unitCore" },
  { field: "proc_rss_mb", title: "system.procMem", unit: "MB" },
];

/** A GPU series has values (an all-null field, say temperature without NVML, draws no chart). */
export function gpuHas(gpus: SystemGpu[], field: GpuField): boolean {
  return gpus.some((g) => g[field].some((v) => v != null));
}

export function gpuName(g: SystemGpu, several: boolean): string {
  return several ? `GPU ${g.index}` : "GPU";
}

/** One column per GPU on the union of the sample times (each GPU keeps its own clock). */
export function gpuTable(gpus: SystemGpu[], field: GpuField, unit: string): Table {
  const several = gpus.length > 1;
  const times = [...new Set(gpus.flatMap((g) => g.t_s))].sort((a, b) => a - b);
  const lookup = gpus.map((g) => new Map(g.t_s.map((t, i) => [t, g[field][i]] as const)));
  return {
    header: [tr("chart.secondsSinceStart"), ...gpus.map((g) => `${gpuName(g, several)} (${unit})`)],
    rows: times.map((t) => [String(t), ...lookup.map((m) => f1(m.get(t)))]),
  };
}

export function hostTable(host: NonNullable<TrainingSystem["host"]>, field: HostField, unit: string): Table {
  return { header: [tr("chart.secondsSinceStart"), `${field} (${unit})`], rows: host.t_s.map((t, i) => [String(t), f1(host[field][i])]) };
}

export function fmtEnergyWh(wh: number | null | undefined): string {
  return wh == null ? NO_VALUE : `${wh.toFixed(wh < 10 ? 2 : 1)} Wh`;
}
