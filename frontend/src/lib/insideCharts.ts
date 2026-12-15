// ECharts options of the "Inside the model" views. Only layout and colour live here: every
// number comes from the API (src/api/inside.py).
import type { EChartsCoreOption } from "echarts/core";
import { t as tr } from "../i18n";
import type { AttentionEntropy, EpochMap, HistogramSet, LlrdStudy } from "./api";
import { blockName } from "./blocks";
import {
  type ChartTheme,
  type HeatScale,
  SANS,
  axisLabel,
  axisLine,
  axisName,
  esc,
  gridLines,
  heatFrame,
  heatSeries,
  heatVisualMap,
  legendStyle,
  rampAt,
  scaleTicks,
  sci,
  tooltipStyle,
} from "./charts";

const Y_LABEL = 120;

export type MapMode = "values" | "change";

export interface EpochCells {
  /** [epoch index, layer index, plotted value, raw value, change] */
  cells: [number, number, number, number, number | null][];
  min: number;
  max: number;
}

/** Cells of a layer x epoch map: the values (log10 on a log metric) or their change. */
export function epochCells(m: EpochMap, mode: MapMode): EpochCells {
  const cells: EpochCells["cells"] = [];
  let min = Infinity;
  let max = -Infinity;
  m.values.forEach((row, yi) =>
    row.forEach((raw, xi) => {
      const change = m.change[yi]?.[xi] ?? null;
      const shown = mode === "change" ? change : raw;
      if (shown == null || !Number.isFinite(shown) || raw == null) return;
      if (mode === "values" && m.log && raw <= 0) return;
      const plotted = mode === "values" && m.log ? Math.log10(raw) : shown;
      cells.push([xi, yi, plotted, raw, change]);
      min = Math.min(min, plotted);
      max = Math.max(max, plotted);
    }),
  );
  if (!cells.length) return { cells, min: 0, max: 1 };
  if (mode === "change") {
    const r = Math.max(Math.abs(min), Math.abs(max), 1e-9);
    return { cells, min: -r, max: r };
  }
  if (m.unit_range) return { cells, min: 0, max: 1 };
  if (max - min < 1e-12) return { cells, min: min - 0.5, max: max + 0.5 };
  return { cells, min, max };
}

function signed(v: number): string {
  return `${v >= 0 ? "+" : ""}${v.toPrecision(2)}`;
}

/** Colour scale of a layer x epoch map: sequential for the values, diverging for the change. */
export function epochScale(m: EpochMap, mode: MapMode, t: ChartTheme): HeatScale {
  const { min, max } = epochCells(m, mode);
  const change = mode === "change";
  return {
    colors: change ? t.diverging : t.heat,
    ticks: scaleTicks(min, max, { log: mode === "values" && m.log, signed: change }),
  };
}

/** Layer x epoch map (first layer on top). "change" colours how far each layer moved from the
 * first epoch, on a diverging scale centred at zero. */
export function epochMapOption(m: EpochMap, mode: MapMode, t: ChartTheme): EChartsCoreOption {
  const { cells, min, max } = epochCells(m, mode);
  const change = mode === "change";
  const step = Math.max(1, Math.ceil(m.epochs.length / 15));
  return {
    ...heatFrame(t, {
      left: Y_LABEL,
      xName: tr("chart.epoch"),
      xLabels: m.epochs.map(String),
      xInterval: (i: number) => i % step === 0,
      yData: m.layers,
    }),
    tooltip: {
      ...tooltipStyle(t),
      position: "top",
      formatter: (p: { data: [number, number, number, number, number | null] }) => {
        const [xi, yi, , raw, delta] = p.data;
        const extra = delta == null ? "" : `<br/>${esc(m.change_label)}: <b>${signed(delta)}</b>`;
        return `${esc(blockName(m.layers[yi] ?? ""))}<br/>${tr("inside.tipEpoch", { n: m.epochs[xi] ?? "" })}<br/>${esc(m.label)}: <b>${sci(raw)}</b>${extra}`;
      },
    },
    visualMap: heatVisualMap(t, min, max, change ? t.diverging : t.heat),
    series: heatSeries(t, cells),
  };
}

/** log10 step size per block against the straight line the LLRD schedule sets. */
export function llrdOption(l: LlrdStudy, t: ChartTheme): EChartsCoreOption {
  const measured = t.series[0] ?? t.ink;
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 64, right: 16, top: 32, bottom: 44 },
    legend: legendStyle(t),
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      axisPointer: { type: "cross", lineStyle: { color: t.ruleStrong, type: "solid" }, crossStyle: { color: t.ruleStrong, type: "solid" } },
    },
    xAxis: {
      type: "category",
      data: l.blocks,
      name: tr("llrd.xAxis"),
      nameLocation: "middle",
      nameGap: 30,
      ...axisName(t),
      ...axisLine(t),
      axisLabel: axisLabel(t),
    },
    yAxis: {
      type: "value",
      name: "log10 ||dw|| per step",
      ...axisName(t),
      scale: true,
      axisLabel: axisLabel(t),
      ...axisLine(t),
      ...gridLines(t),
    },
    series: [
      {
        type: "line",
        name: tr("llrd.measured"),
        data: l.measured,
        symbol: "circle",
        symbolSize: 8,
        color: measured,
        itemStyle: { color: measured, borderColor: t.surface, borderWidth: 2 },
        lineStyle: { width: 0 },
      },
      {
        type: "line",
        name: tr("llrd.schedule"),
        data: l.schedule,
        symbol: "none",
        color: t.ink3,
        lineStyle: { width: 2, color: t.ink3, join: "round", cap: "round" },
      },
    ],
  };
}

/** Blocks x heads attention entropy on a fixed 0-1 scale (first block on top). */
export function attentionOption(a: AttentionEntropy, t: ChartTheme): EChartsCoreOption {
  const cells: [number, number, number][] = [];
  a.z.forEach((row, yi) =>
    row.forEach((v, xi) => {
      if (v != null) cells.push([xi, yi, v]);
    }),
  );
  return {
    ...heatFrame(t, {
      left: Y_LABEL,
      xName: tr("attn.head"),
      xLabels: Array.from({ length: a.heads }, (_, h) => String(h + 1)),
      xInterval: () => true,
      yData: a.blocks,
    }),
    tooltip: {
      ...tooltipStyle(t),
      position: "top",
      formatter: (p: { data: [number, number, number] }) =>
        tr("attn.tip", { block: esc(blockName(a.blocks[p.data[1]] ?? "")), head: p.data[0] + 1, value: p.data[2].toFixed(3) }),
    },
    visualMap: heatVisualMap(t, 0, 1),
    series: heatSeries(t, cells),
  };
}

/** Entropy is a 0-1 sequential scale. */
export function attentionScale(t: ChartTheme): HeatScale {
  return { colors: t.heat, ticks: scaleTicks(0, 1) };
}

function centers(edges: number[]): number[] {
  return edges.slice(0, -1).map((e, i) => (e + (edges[i + 1] ?? e)) / 2);
}

function tick(v: number): string {
  return v === 0 ? "0" : Math.abs(v) < 0.01 || Math.abs(v) >= 1000 ? v.toExponential(1) : v.toPrecision(2);
}

const valueAxisName = (h: HistogramSet) => (h.kind === "weights" ? tr("hist.weightValue") : tr("hist.gradientValue"));

/** Distribution of one layer group at one epoch. */
export function histogramOption(h: HistogramSet, epoch: number, t: ChartTheme): EChartsCoreOption {
  const point = h.series.find((s) => s.epoch === epoch) ?? h.series[h.series.length - 1];
  const xs = point ? centers(point.edges) : [];
  return {
    animation: false,
    color: t.series,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 64, right: 16, top: 16, bottom: 44 },
    tooltip: { ...tooltipStyle(t), trigger: "axis", axisPointer: { type: "line", lineStyle: { color: t.ruleStrong, type: "solid" } } },
    xAxis: {
      type: "category",
      data: xs.map(tick),
      name: valueAxisName(h),
      nameLocation: "middle",
      nameGap: 30,
      ...axisName(t),
      axisLabel: axisLabel(t, { interval: Math.max(0, Math.ceil(xs.length / 8) - 1) }),
      ...axisLine(t),
    },
    // Counts are often concentrated in a bin or two (a weight tensor is almost all in the middle
    // one): a log axis keeps the tails readable. Empty bins have no bar on it.
    yAxis: {
      type: "log",
      logBase: 10,
      name: tr("hist.count"),
      ...axisName(t),
      axisLabel: axisLabel(t),
      ...axisLine(t),
      ...gridLines(t),
    },
    series: [
      {
        type: "bar",
        data: point ? point.counts.map((c) => (c > 0 ? c : null)) : [],
        barCategoryGap: "5%",
        itemStyle: { color: t.series[0] },
      },
    ],
  };
}

const RIDGE_GAP = 0.6;

/** The same group epoch after epoch: one line per epoch, first epoch at the bottom, all scaled
 * by the tallest bin of the set (log of the count) so the widening or shifting of the distribution shows. */
export function ridgeOption(h: HistogramSet, t: ChartTheme): EChartsCoreOption {
  const shown = h.series.filter((s) => h.ridge_epochs.includes(s.epoch));
  // Counts on a log scale, like the bar chart: one tall bin would flatten every other line.
  const peak = Math.log1p(Math.max(1, ...shown.flatMap((s) => s.counts)));
  const last = Math.max(1, shown.length - 1);
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 64, right: 16, top: 16, bottom: 44 },
    tooltip: { ...tooltipStyle(t), trigger: "item", formatter: (p: { seriesName: string }) => esc(p.seriesName) },
    xAxis: {
      type: "value",
      scale: true,
      name: valueAxisName(h),
      nameLocation: "middle",
      nameGap: 30,
      ...axisName(t),
      axisLabel: axisLabel(t, { formatter: (v: number) => tick(v) }),
      ...axisLine(t),
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: (shown.length - 1) * RIDGE_GAP + 1.1,
      interval: RIDGE_GAP,
      axisLabel: axisLabel(t, { formatter: (v: number) => String(shown[Math.round(v / RIDGE_GAP)]?.epoch ?? "") }),
      name: tr("chart.epoch"),
      ...axisName(t),
      ...axisLine(t),
      ...gridLines(t),
    },
    series: shown.map((s, n) => ({
      type: "line",
      name: tr("hist.series", { n: s.epoch }),
      showSymbol: false,
      lineStyle: { width: 1.5, join: "round", color: rampAt(t.heat, 0.3 + 0.7 * (n / last)) },
      data: centers(s.edges).map((x, i) => [x, n * RIDGE_GAP + Math.log1p(s.counts[i] ?? 0) / peak]),
    })),
  };
}
