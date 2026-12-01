import type { EChartsCoreOption } from "echarts/core";
import type { LayerHeatmap, RunDetail } from "./api";

/** Sequential palette (perceptually ordered, readable on light and dark backgrounds). */
export const HEAT_COLORS = [
  "#440154", "#482878", "#3e4989", "#31688e", "#26828e",
  "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725",
];

export interface ChartTheme {
  text: string;
  muted: string;
  grid: string;
  series: string[];
}

export const LIGHT: ChartTheme = {
  text: "#18181b",
  muted: "#62626b",
  grid: "#e4e4e7",
  series: ["#1d4ed8", "#c2410c", "#15803d", "#7e22ce"],
};
export const DARK: ChartTheme = {
  text: "#ececef",
  muted: "#9a9aa5",
  grid: "#2b2b33",
  series: ["#6c9bff", "#fb923c", "#4ade80", "#c084fc"],
};

export function themeFor(dark: boolean): ChartTheme {
  return dark ? DARK : LIGHT;
}

export interface HeatData {
  /** [x index, y index, plotted value (log10 on a log scale), raw value] */
  cells: [number, number, number, number][];
  min: number;
  max: number;
}

/** Cells of a heatmap. On a log scale values <= 0 have no colour and are left out. */
export function heatData(h: LayerHeatmap): HeatData {
  const cells: [number, number, number, number][] = [];
  let min = Infinity;
  let max = -Infinity;
  h.z.forEach((row, yi) =>
    row.forEach((raw, xi) => {
      if (raw == null || !Number.isFinite(raw)) return;
      if (h.log && raw <= 0) return;
      const plotted = h.log ? Math.log10(raw) : raw;
      cells.push([xi, yi, plotted, raw]);
      min = Math.min(min, plotted);
      max = Math.max(max, plotted);
    }),
  );
  if (h.unit_range) return { cells, min: 0, max: 1 };
  if (!cells.length) return { cells, min: 0, max: 1 };
  if (max - min < 1e-12) return { cells, min: min - 0.5, max: max + 0.5 };
  return { cells, min, max };
}

export function esc(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

export function sci(v: number): string {
  return v === 0 ? "0" : Math.abs(v) < 0.01 || Math.abs(v) >= 1000 ? v.toExponential(2) : v.toPrecision(3);
}

export function fmtScale(v: number, log: boolean): string {
  return log ? `1e${Math.round(v)}` : Number(v).toPrecision(2);
}

/** Layer x time heatmap: y = layers in depth order (first layer on top), x = epochs. */
export function heatmapOption(h: LayerHeatmap, t: ChartTheme): EChartsCoreOption {
  const { cells, min, max } = heatData(h);
  const xLabels = h.x.map((x) => String(Math.floor(x) + 1));
  const epochsShown = new Set(xLabels).size;
  const step = Math.max(1, Math.ceil(epochsShown / 12));
  const firstOfEpoch = (i: number) => i === 0 || xLabels[i] !== xLabels[i - 1];
  return {
    animation: false,
    textStyle: { color: t.muted },
    grid: { left: 96, right: 24, top: 12, bottom: 72 },
    tooltip: {
      position: "top",
      formatter: (p: { data: [number, number, number, number] }) => {
        const [xi, yi, , raw] = p.data;
        const x = h.x[xi] ?? 0;
        return `${esc(h.y[yi] ?? "")}<br/>epoch ${(x + 1).toFixed(1)}<br/>${esc(h.label)}: <b>${sci(raw)}</b>`;
      },
    },
    xAxis: {
      type: "category",
      data: xLabels,
      name: "Epoch",
      nameLocation: "middle",
      nameGap: 28,
      axisLabel: {
        color: t.muted,
        interval: (i: number) => firstOfEpoch(i) && (Number(xLabels[i]) - 1) % step === 0,
      },
      axisLine: { lineStyle: { color: t.grid } },
      splitArea: { show: false },
    },
    yAxis: {
      type: "category",
      data: h.y,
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
      text: [fmtScale(max, h.log), fmtScale(min, h.log)],
      formatter: (v: number) => fmtScale(v, h.log),
      inRange: { color: HEAT_COLORS },
    },
    series: [
      {
        type: "heatmap",
        data: cells,
        progressive: 0,
        emphasis: { itemStyle: { borderColor: t.text, borderWidth: 1 } },
      },
    ],
  };
}

export function lossOption(d: RunDetail, t: ChartTheme): EChartsCoreOption {
  return lineOption(
    d.curves.map((c) => c.epoch),
    [
      { name: "Train loss", data: d.curves.map((c) => c.train_loss) },
      { name: "Validation loss", data: d.curves.map((c) => c.val_loss) },
    ],
    t,
    "Loss",
  );
}

export function metricOption(d: RunDetail, t: ChartTheme): EChartsCoreOption {
  return lineOption(
    d.curves.map((c) => c.epoch),
    [{ name: `Validation ${d.metric_name}`, data: d.curves.map((c) => c.val_metric) }],
    t,
    d.metric_name,
  );
}

function lineOption(
  epochs: number[],
  series: { name: string; data: (number | null | undefined)[] }[],
  t: ChartTheme,
  yName: string,
): EChartsCoreOption {
  return {
    animation: false,
    color: t.series,
    textStyle: { color: t.muted },
    grid: { left: 56, right: 16, top: 36, bottom: 40 },
    legend: { top: 0, textStyle: { color: t.muted }, icon: "roundRect" },
    tooltip: { trigger: "axis" },
    xAxis: {
      type: "category",
      data: epochs,
      name: "Epoch",
      nameLocation: "middle",
      nameGap: 26,
      axisLine: { lineStyle: { color: t.grid } },
      axisLabel: { color: t.muted },
    },
    yAxis: {
      type: "value",
      name: yName,
      scale: true,
      nameTextStyle: { color: t.muted },
      axisLabel: { color: t.muted },
      splitLine: { lineStyle: { color: t.grid } },
    },
    series: series.map((s) => ({
      type: "line",
      name: s.name,
      data: s.data,
      showSymbol: epochs.length <= 40,
      symbolSize: 5,
      connectNulls: false,
      lineStyle: { width: 2 },
    })),
  };
}
