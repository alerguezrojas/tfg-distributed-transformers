// ECharts options of the "Inside the model" views. Only layout and colour live here: every
// number comes from the API (src/api/inside.py).
import type { EChartsCoreOption } from "echarts/core";
import type { AttentionEntropy, EpochMap, HistogramSet, LlrdStudy } from "./api";
import { type ChartTheme, HEAT_COLORS, esc, fmtScale, sci } from "./charts";

/** Diverging palette for a change against a reference: blue = lower, red = higher. */
export const DIVERGING_COLORS = ["#2166ac", "#67a9cf", "#d1e5f0", "#e5e7eb", "#fddbc7", "#ef8a62", "#b2182b"];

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

const AXIS_BOTTOM = 72;

/** Layer x epoch map (first layer on top). "change" colours how far each layer moved from the
 * first epoch, on a diverging scale centred at zero. */
export function epochMapOption(m: EpochMap, mode: MapMode, t: ChartTheme): EChartsCoreOption {
  const { cells, min, max } = epochCells(m, mode);
  const logScale = mode === "values" && m.log;
  const change = mode === "change";
  const step = Math.max(1, Math.ceil(m.epochs.length / 15));
  return {
    animation: false,
    textStyle: { color: t.muted },
    grid: { left: 96, right: 24, top: 12, bottom: AXIS_BOTTOM },
    tooltip: {
      position: "top",
      formatter: (p: { data: [number, number, number, number, number | null] }) => {
        const [xi, yi, , raw, delta] = p.data;
        const extra = delta == null ? "" : `<br/>${esc(m.change_label)}: <b>${signed(delta)}</b>`;
        return `${esc(m.layers[yi] ?? "")}<br/>epoch ${m.epochs[xi]}<br/>${esc(m.label)}: <b>${sci(raw)}</b>${extra}`;
      },
    },
    xAxis: {
      type: "category",
      data: m.epochs.map(String),
      name: "Epoch",
      nameLocation: "middle",
      nameGap: 28,
      axisLabel: { color: t.muted, interval: (i: number) => i % step === 0 },
      axisLine: { lineStyle: { color: t.grid } },
    },
    yAxis: {
      type: "category",
      data: m.layers,
      inverse: true,
      axisLabel: { color: t.muted, fontSize: 11 },
      axisLine: { lineStyle: { color: t.grid } },
    },
    visualMap: {
      type: "continuous",
      min,
      max,
      dimension: 2,
      orient: "horizontal",
      left: "center",
      bottom: 0,
      itemWidth: 12,
      itemHeight: 220,
      calculable: false,
      textStyle: { color: t.muted },
      text: change ? [signed(max), signed(min)] : [fmtScale(max, logScale), fmtScale(min, logScale)],
      formatter: (v: number) => (change ? signed(v) : fmtScale(v, logScale)),
      inRange: { color: change ? DIVERGING_COLORS : HEAT_COLORS },
    },
    series: [
      { type: "heatmap", data: cells, progressive: 0, emphasis: { itemStyle: { borderColor: t.text, borderWidth: 1 } } },
    ],
  };
}

/** log10 step size per block against the straight line the LLRD schedule sets. */
export function llrdOption(l: LlrdStudy, t: ChartTheme): EChartsCoreOption {
  return {
    animation: false,
    color: t.series,
    textStyle: { color: t.muted },
    grid: { left: 64, right: 16, top: 36, bottom: 44 },
    legend: { top: 0, textStyle: { color: t.muted }, icon: "roundRect" },
    tooltip: { trigger: "axis" },
    xAxis: {
      type: "category",
      data: l.blocks,
      name: "Block (input to output)",
      nameLocation: "middle",
      nameGap: 30,
      axisLine: { lineStyle: { color: t.grid } },
      axisLabel: { color: t.muted },
    },
    yAxis: {
      type: "value",
      name: "log10 ||dw|| per step",
      nameTextStyle: { color: t.muted },
      scale: true,
      axisLabel: { color: t.muted },
      splitLine: { lineStyle: { color: t.grid } },
    },
    series: [
      { type: "line", name: "Measured", data: l.measured, symbolSize: 8, lineStyle: { width: 0 } },
      { type: "line", name: "LLRD schedule", data: l.schedule, showSymbol: false, lineStyle: { width: 2, type: "dashed" } },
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
    animation: false,
    textStyle: { color: t.muted },
    grid: { left: 120, right: 24, top: 12, bottom: AXIS_BOTTOM },
    tooltip: {
      position: "top",
      formatter: (p: { data: [number, number, number] }) =>
        `${esc(a.blocks[p.data[1]] ?? "")}, head ${p.data[0]}<br/>entropy <b>${p.data[2].toFixed(3)}</b>`,
    },
    xAxis: {
      type: "category",
      data: Array.from({ length: a.heads }, (_, h) => `h${h}`),
      name: "Head",
      nameLocation: "middle",
      nameGap: 28,
      axisLabel: { color: t.muted },
      axisLine: { lineStyle: { color: t.grid } },
    },
    yAxis: {
      type: "category",
      data: a.blocks,
      inverse: true,
      axisLabel: { color: t.muted, fontSize: 11 },
      axisLine: { lineStyle: { color: t.grid } },
    },
    visualMap: {
      type: "continuous",
      min: 0,
      max: 1,
      dimension: 2,
      orient: "horizontal",
      left: "center",
      bottom: 0,
      itemWidth: 12,
      itemHeight: 220,
      calculable: false,
      textStyle: { color: t.muted },
      text: ["1", "0"],
      inRange: { color: HEAT_COLORS },
    },
    series: [
      { type: "heatmap", data: cells, progressive: 0, emphasis: { itemStyle: { borderColor: t.text, borderWidth: 1 } } },
    ],
  };
}

function centers(edges: number[]): number[] {
  return edges.slice(0, -1).map((e, i) => (e + (edges[i + 1] ?? e)) / 2);
}

function tick(v: number): string {
  return v === 0 ? "0" : Math.abs(v) < 0.01 || Math.abs(v) >= 1000 ? v.toExponential(1) : v.toPrecision(2);
}

const valueAxisName = (h: HistogramSet) => (h.kind === "weights" ? "Weight value" : "Gradient value");

/** Distribution of one layer group at one epoch. */
export function histogramOption(h: HistogramSet, epoch: number, t: ChartTheme): EChartsCoreOption {
  const point = h.series.find((s) => s.epoch === epoch) ?? h.series[h.series.length - 1];
  const xs = point ? centers(point.edges) : [];
  return {
    animation: false,
    color: t.series,
    textStyle: { color: t.muted },
    grid: { left: 64, right: 16, top: 16, bottom: 44 },
    tooltip: { trigger: "axis" },
    xAxis: {
      type: "category",
      data: xs.map(tick),
      name: valueAxisName(h),
      nameLocation: "middle",
      nameGap: 30,
      axisLabel: { color: t.muted, interval: Math.max(0, Math.ceil(xs.length / 8) - 1) },
      axisLine: { lineStyle: { color: t.grid } },
    },
    yAxis: {
      type: "value",
      name: "Count",
      nameTextStyle: { color: t.muted },
      axisLabel: { color: t.muted },
      splitLine: { lineStyle: { color: t.grid } },
    },
    series: [{ type: "bar", data: point ? point.counts : [], barCategoryGap: "5%" }],
  };
}

const RIDGE_GAP = 0.6;

/** The same group epoch after epoch: one line per epoch, first epoch at the bottom, all scaled
 * by the tallest bin of the set so the widening or shifting of the distribution shows. */
export function ridgeOption(h: HistogramSet, t: ChartTheme): EChartsCoreOption {
  const shown = h.series.filter((s) => h.ridge_epochs.includes(s.epoch));
  const peak = Math.max(1, ...shown.flatMap((s) => s.counts));
  const last = Math.max(1, shown.length - 1);
  return {
    animation: false,
    textStyle: { color: t.muted },
    grid: { left: 64, right: 16, top: 16, bottom: 44 },
    tooltip: { trigger: "item", formatter: (p: { seriesName: string }) => esc(p.seriesName) },
    xAxis: {
      type: "value",
      scale: true,
      name: valueAxisName(h),
      nameLocation: "middle",
      nameGap: 30,
      axisLabel: { color: t.muted, formatter: (v: number) => tick(v) },
      axisLine: { lineStyle: { color: t.grid } },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: (shown.length - 1) * RIDGE_GAP + 1.1,
      interval: RIDGE_GAP,
      axisLabel: { color: t.muted, formatter: (v: number) => String(shown[Math.round(v / RIDGE_GAP)]?.epoch ?? "") },
      name: "Epoch",
      nameTextStyle: { color: t.muted },
      splitLine: { lineStyle: { color: t.grid } },
    },
    series: shown.map((s, n) => ({
      type: "line",
      name: `epoch ${s.epoch}`,
      showSymbol: false,
      lineStyle: { width: 1.5, color: HEAT_COLORS[Math.round((n / last) * (HEAT_COLORS.length - 1))] },
      data: centers(s.edges).map((x, i) => [x, n * RIDGE_GAP + (s.counts[i] ?? 0) / peak]),
    })),
  };
}
