// ECharts options of the Training tab. Colours follow the system: validation loss pink, training
// grey and dashed, the main validation metric in the accent, the test line in the orange of the
// second categorical series; any further series take the remaining ones.
import type { EChartsCoreOption } from "echarts/core";
import { t as tr } from "../i18n";
import type { RunDetail, SystemGpu, TrainingPace, TrainingSystem } from "./api";
import {
  SANS,
  axisLabel,
  axisLine,
  axisName,
  esc,
  fmtValue,
  gridLines,
  legendStyle,
  lineOption,
  lossShadeFrom,
  tooltipStyle,
  type ChartTheme,
  type Line,
} from "./charts";
import { fmtClock, metricSeries, testLabel, type GpuField, type HostField } from "./training";

/** Loss per epoch with the best epoch marked and, when the verdict says the validation loss
 * rises, that stretch shaded (as in the Overview). */
export function lossCurves(d: RunDetail, t: ChartTheme): EChartsCoreOption {
  const shade = lossShadeFrom(d);
  const last = d.curves[d.curves.length - 1]?.epoch;
  return lineOption(
    d.curves.map((c) => c.epoch),
    [
      { name: tr("chart.validation"), color: t.valLoss, data: d.curves.map((c) => c.val_loss) },
      { name: tr("chart.train"), color: t.train, data: d.curves.map((c) => c.train_loss), dashed: true },
    ],
    t,
    { bestEpoch: d.verdict.best_epoch, shade: shade != null && last != null ? [shade, last] : null },
  );
}

/** Every validation metric of the epoch table. The main one is the accent, solid and ringed at its
 * best epoch; the others take the next colours (dotted once the palette runs out), and the test value of
 * the main metric is a horizontal line when the run was evaluated. */
export function metricCurves(d: RunDetail, t: ChartTheme): EChartsCoreOption {
  const series = metricSeries(d);
  const others = t.series.slice(1);
  let n = 0;
  const lines: Line[] = series.map((s) => {
    if (s.main) return { name: s.label, color: t.accent, data: s.values };
    const color = others[n % others.length] ?? t.ink2;
    const line = { name: s.label, color, data: s.values, dotted: n >= others.length };
    n += 1;
    return line;
  });
  // The main series first, so the marks (which hang from the first series) belong to it.
  lines.sort((a, b) => Number(b.color === t.accent) - Number(a.color === t.accent));
  const best = d.verdict.best_epoch;
  const main = series.find((s) => s.main);
  const at = d.curves.findIndex((c) => c.epoch === best);
  const value = main && at >= 0 ? main.values[at] : null;
  const label = testLabel(d);
  return lineOption(d.curves.map((c) => c.epoch), lines, t, {
    best: best != null && value != null ? { epoch: best, value } : null,
    bestEpoch: best,
    hline: label && d.run.test != null ? { value: d.run.test, label, color: t.series[1] ?? t.accent } : null,
  });
}

/** Learning rate per epoch, on a log axis when it spans more than two decades. */
export function lrCurve(epochs: number[], lr: (number | null)[], bestEpoch: number | null | undefined, t: ChartTheme): EChartsCoreOption {
  const known = lr.filter((v): v is number => v != null && v > 0);
  const log = known.length > 1 && Math.max(...known) / Math.min(...known) > 100;
  return lineOption(epochs, [{ name: tr("curves.lr"), color: t.series[2] ?? t.accent, data: lr }], t, {
    bestEpoch,
    log,
    fmt: (v) => fmtValue(v, 3),
  });
}

// -- Pace ------------------------------------------------------------------------------------

type Point = number | null | undefined;

/** The unit above the value axis, left aligned with it. */
function unitName(t: ChartTheme, unit: string) {
  return unit ? { name: unit, nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13, align: "left" as const } } : {};
}

/** Bars per epoch (seconds, samples/s). */
export function epochBars(epochs: number[], values: Point[], name: string, fmt: (v: number) => string, t: ChartTheme, unit = ""): EChartsCoreOption {
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 56, right: 16, top: 32, bottom: 40 },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: t.surface2, opacity: 0.6 } },
      formatter: (ps: { name: string; value: number | null }[]) =>
        `${tr("chart.epochN", { n: ps[0]?.name ?? "" })}<br/>${esc(name)}: <b>${ps[0]?.value == null ? "-" : fmt(ps[0].value)}</b>`,
    },
    xAxis: {
      type: "category",
      data: epochs.map(String),
      name: tr("chart.epoch"),
      nameLocation: "middle",
      nameGap: 26,
      ...axisName(t),
      axisLabel: axisLabel(t),
      ...axisLine(t),
    },
    yAxis: { type: "value", ...unitName(t, unit), axisLabel: axisLabel(t), axisLine: { show: false }, axisTick: { show: false }, ...gridLines(t) },
    series: [
      {
        type: "bar",
        name,
        data: values.map((v) => v ?? null),
        itemStyle: { color: t.accent, borderRadius: [3, 3, 0, 0] },
        barMaxWidth: 36,
        emphasis: { disabled: true },
      },
    ],
  };
}

/** Per-batch series over the fractional epoch: lines, optionally stacked as areas. */
export function batchLines(
  progress: number[],
  lines: { name: string; color: string; data: Point[] }[],
  t: ChartTheme,
  opts: { stacked?: boolean; fmt?: (v: number) => string; showLegend?: boolean; unit?: string; axisFmt?: (v: number) => string } = {},
): EChartsCoreOption {
  const fmt = opts.fmt ?? ((v: number) => fmtValue(v, 3));
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 56, right: 16, top: opts.showLegend ? 56 : 32, bottom: 40 },
    legend: opts.showLegend ? { ...legendStyle(t), itemWidth: 18 } : { show: false },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: t.ruleStrong, width: 1 } },
      formatter: (ps: { value: [number, number | null]; marker: string; seriesName: string }[]) =>
        [tr("chart.epochN", { n: Number(ps[0]?.value[0]).toFixed(2) }), ...ps.map((p) => `${p.marker} ${esc(p.seriesName)}: <b>${p.value[1] == null ? "-" : fmt(p.value[1])}</b>`)].join("<br/>"),
    },
    xAxis: {
      type: "value",
      name: tr("chart.epoch"),
      nameLocation: "middle",
      nameGap: 26,
      ...axisName(t),
      min: "dataMin",
      max: "dataMax",
      // The ends are wherever the first and last batch fell (0.18...): their labels would crowd the
      // round ticks next to them.
      axisLabel: axisLabel(t, { formatter: (v: number) => String(Math.round(v * 100) / 100), showMinLabel: false, showMaxLabel: false }),
      axisLine: { show: false },
      axisTick: { show: false },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      ...unitName(t, opts.unit ?? ""),
      axisLabel: axisLabel(t, opts.axisFmt ? { formatter: opts.axisFmt } : {}),
      axisLine: { show: false },
      axisTick: { show: false },
      ...gridLines(t),
    },
    series: lines.map((l) => ({
      type: "line",
      name: l.name,
      data: l.data.flatMap((v, i) => (v == null || progress[i] == null ? [] : [[progress[i], v]])),
      symbol: "none",
      color: l.color,
      itemStyle: { color: l.color },
      lineStyle: { width: 2, color: l.color, join: "round" },
      ...(opts.stacked ? { stack: "time", areaStyle: { color: l.color, opacity: 0.25 } } : {}),
      emphasis: { disabled: true },
    })),
  };
}

export function pacePerEpoch(p: TrainingPace, which: "time_s" | "samples_per_s", t: ChartTheme): EChartsCoreOption {
  const e = p.epochs;
  const name = which === "time_s" ? tr("pace.seconds") : tr("pace.samplesPerS");
  return epochBars(e?.epochs ?? [], e?.[which] ?? [], name, (v) => v.toFixed(1), t, which === "time_s" ? tr("pace.unitSeconds") : tr("pace.unitSamples"));
}

// -- System ------------------------------------------------------------------------------------

const GAP_FACTOR = 3;

/** The points of a series with the line cut where the sampler stopped (an interval over three times
 * the usual one): what happened there is unknown. A sample alone between two cuts is drawn as a dot. */
export function withGaps(times: number[], data: Point[]): (unknown[] | { value: unknown[]; symbol: string; symbolSize: number })[] {
  const pts = data.flatMap((v, i) => (v == null || times[i] == null ? [] : [[times[i]!, v] as [number, number]]));
  const steps = pts.slice(1).map((p, i) => p[0] - pts[i]![0]);
  const usual = [...steps].sort((a, b) => a - b)[Math.floor((steps.length - 1) / 2)] ?? 0;
  const cut = (i: number) => i >= 0 && i < steps.length && steps[i]! > GAP_FACTOR * usual;
  return pts.flatMap((p, i) => {
    const alone = (i === 0 || cut(i - 1)) && (i === pts.length - 1 || cut(i)) && pts.length > 1;
    const point = alone ? { value: p, symbol: "circle", symbolSize: 4 } : p;
    return cut(i) ? [point, [p[0] + steps[i]! / 2, null]] : [point];
  });
}

/** Lines over the time since the first sample, one per GPU (or one for the host). */
export function timeLines(lines: { name: string; color: string; t: number[]; data: Point[] }[], unit: string, t: ChartTheme): EChartsCoreOption {
  const many = lines.length > 1;
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 56, right: 16, top: many ? 56 : 32, bottom: 40 },
    legend: many ? { ...legendStyle(t), itemWidth: 18 } : { show: false },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: t.ruleStrong, width: 1 } },
      formatter: (ps: { value: [number, number | null]; marker: string; seriesName: string }[]) =>
        [tr("chart.sinceStart", { clock: fmtClock(Number(ps[0]?.value[0])) }), ...ps.map((p) => `${p.marker} ${esc(p.seriesName)}: <b>${p.value[1] == null ? "-" : `${fmtValue(p.value[1], 3)} ${esc(unit)}`}</b>`)].join("<br/>"),
    },
    xAxis: {
      type: "value",
      name: tr("chart.timeSinceStart"),
      nameLocation: "middle",
      nameGap: 26,
      ...axisName(t),
      min: 0,
      max: "dataMax",
      // The last sample falls anywhere: its label would crowd the round tick before it.
      axisLabel: axisLabel(t, { formatter: (v: number) => fmtClock(v), showMaxLabel: false }),
      axisLine: { show: false },
      axisTick: { show: false },
      splitLine: { show: false },
    },
    yAxis: { type: "value", scale: false, ...unitName(t, unit), axisLabel: axisLabel(t), axisLine: { show: false }, axisTick: { show: false }, ...gridLines(t) },
    series: lines.map((l) => ({
      type: "line",
      name: l.name,
      data: withGaps(l.t, l.data),
      symbol: "none",
      color: l.color,
      itemStyle: { color: l.color },
      lineStyle: { width: 2, color: l.color, join: "round" },
      emphasis: { disabled: true },
    })),
  };
}

export function gpuChart(gpus: SystemGpu[], field: GpuField, unit: string, t: ChartTheme): EChartsCoreOption {
  const several = gpus.length > 1;
  return timeLines(
    gpus.map((g, i) => ({ name: several ? `GPU ${g.index}` : "GPU", color: t.series[i % t.series.length] ?? t.accent, t: g.t_s, data: g[field] })),
    unit,
    t,
  );
}

export function hostChart(host: NonNullable<TrainingSystem["host"]>, field: HostField, unit: string, t: ChartTheme): EChartsCoreOption {
  return timeLines([{ name: field, color: t.series[0] ?? t.accent, t: host.t_s, data: host[field] }], unit, t);
}
