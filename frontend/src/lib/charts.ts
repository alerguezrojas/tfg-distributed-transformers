import type { EChartsCoreOption } from "echarts/core";
import type { LayerHeatmap, RunDetail } from "./api";

export const SANS = '"IBM Plex Sans", ui-sans-serif, system-ui, sans-serif';
export const MONO = '"IBM Plex Mono", ui-monospace, Menlo, Consolas, monospace';

/** Colours of the charts. Canvas cannot read CSS variables, so they repeat the tokens of
 * src/index.css (charts.test.ts checks that they stay equal). */
export interface ChartTheme {
  ink: string;
  ink2: string;
  ink3: string;
  rule: string;
  ruleStrong: string;
  surface: string;
  surface2: string;
  /** Categorical series, in the fixed order of the system: validation, test, then the rest. */
  series: string[];
  /** Sequential single-hue ramp, low to high (in dark the light end is "more"). */
  heat: string[];
  /** Diverging blue (lower) to red (higher) around a neutral grey. */
  diverging: string[];
}

const BLUES = ["#CCE3FD", "#9DC8F7", "#6AABF1", "#338CED", "#2370CD", "#1757AC", "#0E3D7E"];

export const LIGHT: ChartTheme = {
  ink: "#15181c",
  ink2: "#59616b",
  ink3: "#666e77",
  rule: "#e2e5e8",
  ruleStrong: "#c9ced4",
  surface: "#ffffff",
  surface2: "#f0f2f4",
  series: ["#257de0", "#f47230", "#00b894", "#6a4ce2"],
  heat: BLUES,
  diverging: ["#1757ac", "#338ced", "#a9cdf6", "#efefef", "#f5b3a6", "#e5604f", "#b5281c"],
};

export const DARK: ChartTheme = {
  ink: "#e6e8eb",
  ink2: "#9aa3ad",
  ink3: "#838b95",
  rule: "#262b31",
  ruleStrong: "#3a4048",
  surface: "#16191d",
  surface2: "#1c2025",
  series: ["#338ced", "#e76624", "#00a888", "#9887ef"],
  heat: [...BLUES].reverse(),
  diverging: ["#8fc1f7", "#2f7fd6", "#2a4768", "#383838", "#6b3530", "#d4503f", "#f7a596"],
};

export function themeFor(dark: boolean): ChartTheme {
  return dark ? DARK : LIGHT;
}

/** Colour at ``frac`` (0-1) of a ramp, interpolated between its stops. */
export function rampAt(colors: string[], frac: number): string {
  const x = Math.min(Math.max(frac, 0), 1) * (colors.length - 1);
  const i = Math.min(Math.floor(x), colors.length - 2);
  const f = x - i;
  const a = colors[i] ?? "#000000";
  const b = colors[i + 1] ?? a;
  const ch = (c: string, k: number) => parseInt(c.slice(1 + 2 * k, 3 + 2 * k), 16);
  const hex = [0, 1, 2].map((k) => Math.round(ch(a, k) * (1 - f) + ch(b, k) * f).toString(16).padStart(2, "0"));
  return `#${hex.join("")}`;
}

// -- Pieces shared by every chart -------------------------------------------------------------

/** Tooltip: surface background, rule border, Plex Mono values, the faintest shadow. */
export function tooltipStyle(t: ChartTheme) {
  return {
    backgroundColor: t.surface,
    borderColor: t.rule,
    borderWidth: 1,
    padding: [6, 8],
    textStyle: { color: t.ink, fontFamily: MONO, fontSize: 12 },
    extraCssText: "box-shadow:0 1px 3px rgba(0,0,0,.12);border-radius:4px;",
  };
}

/** Axis text: 11 px Plex Mono in ink-2. */
export function axisLabel(t: ChartTheme, extra: Record<string, unknown> = {}) {
  return { color: t.ink2, fontFamily: MONO, fontSize: 11, ...extra };
}

export function axisName(t: ChartTheme) {
  return { nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 11 } };
}

/** Axis line and ticks in rule-strong. */
export function axisLine(t: ChartTheme) {
  return { axisLine: { lineStyle: { color: t.ruleStrong } }, axisTick: { lineStyle: { color: t.ruleStrong } } };
}

/** Horizontal grid lines: 1 px solid rules. */
export function gridLines(t: ChartTheme) {
  return { splitLine: { show: true, lineStyle: { color: t.rule, width: 1, type: "solid" as const } } };
}

/** Legend at the top left, small. */
export function legendStyle(t: ChartTheme) {
  return {
    left: 0,
    top: 0,
    itemWidth: 14,
    itemHeight: 3,
    itemGap: 16,
    icon: "rect",
    textStyle: { color: t.ink2, fontFamily: SANS, fontSize: 12 },
  };
}

// -- Heatmaps ----------------------------------------------------------------------------------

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

/** A real value as short text: two significant digits, scientific outside 0.01-1000
 * (``1.4``, ``3.2e-5``). A log colour scale labels its ends with these, not with the decade. */
export function fmtValue(v: number, digits = 2): string {
  if (v === 0) return "0";
  const abs = Math.abs(v);
  if (abs < 0.01 || abs >= 1000) return v.toExponential(digits - 1).replace("e+", "e");
  return Number(v.toPrecision(digits)).toString();
}

export function fmtScale(v: number, log: boolean): string {
  return log ? fmtValue(10 ** v) : Number(v).toPrecision(2);
}

export interface ScaleTick {
  /** Position along the bar, 0 to 1. */
  frac: number;
  label: string;
}

/** At most ``max`` ticks for a colour scale from ``min`` to ``max``. On a log scale
 * (``min``/``max`` are then exponents) the two ends carry the real values and the powers of ten
 * between them are marked when they do not crowd an end; otherwise even steps. ``signed`` puts
 * a sign on them. */
export function scaleTicks(min: number, max: number, opts: { log?: boolean; signed?: boolean } = {}): ScaleTick[] {
  const span = max - min;
  if (!(span > 0)) return [];
  const fmt = (v: number) => {
    const text = Number(v.toPrecision(2)).toString();
    return opts.signed && v > 0 ? `+${text}` : text;
  };
  const frac = (v: number) => (v - min) / span;
  if (opts.log && !opts.signed) {
    let lo = fmtValue(10 ** min);
    const hi = fmtValue(10 ** max);
    if (lo === hi) lo = fmtValue(10 ** min, 3);
    const out: ScaleTick[] = [{ frac: 0, label: lo }];
    const first = Math.ceil(min - 1e-9);
    const last = Math.floor(max + 1e-9);
    const step = Math.max(1, Math.ceil((last - first) / 3));
    for (let e = first; e <= last; e += step) {
      const f = frac(e);
      if (f > 0.12 && f < 0.88) out.push({ frac: f, label: fmtValue(10 ** e, 1) });
    }
    out.push({ frac: 1, label: fmtValue(10 ** max) === lo ? fmtValue(10 ** max, 3) : hi });
    return out;
  }
  return [0, 0.25, 0.5, 0.75, 1].map((f) => ({ frac: f, label: fmt(min + f * span) }));
}

const AXIS_BOTTOM = 44;
const Y_LABEL_WIDTH = 108;

/** Common frame of a layer x time heatmap: layers (or blocks) on y, a category x axis. */
export function heatFrame(t: ChartTheme, opts: { left: number; xName: string; xLabels: string[]; xInterval: (i: number) => boolean; yData: string[] }) {
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: opts.left, right: 12, top: 8, bottom: AXIS_BOTTOM },
    xAxis: {
      type: "category" as const,
      data: opts.xLabels,
      name: opts.xName,
      nameLocation: "middle" as const,
      nameGap: 26,
      ...axisName(t),
      axisLabel: axisLabel(t, { interval: opts.xInterval }),
      ...axisLine(t),
      splitArea: { show: false },
    },
    yAxis: {
      type: "category" as const,
      data: opts.yData,
      inverse: true,
      axisLabel: axisLabel(t, { width: opts.left - 12, overflow: "truncate" }),
      ...axisLine(t),
    },
  };
}

/** Above this many columns the cells touch: a 1 px gap per cell would read as bars. */
export const DENSE_COLUMNS = 60;

export function heatSeries(t: ChartTheme, cells: unknown[], columns = 0) {
  return [
    {
      type: "heatmap" as const,
      data: cells,
      progressive: 0,
      itemStyle: { borderColor: t.surface, borderWidth: columns > DENSE_COLUMNS ? 0 : 1 },
      emphasis: { itemStyle: { borderColor: t.ink, borderWidth: 1 } },
    },
  ];
}

/** Colour scale of a heatmap (the colours are drawn by <ScaleBar>, not by ECharts). */
export function heatVisualMap(t: ChartTheme, min: number, max: number, colors = t.heat) {
  return { show: false, type: "continuous" as const, min, max, dimension: 2, inRange: { color: colors } };
}

/** Height of a chart box with ``rows`` rows plus the X axis, so nothing scrolls inside it. */
export function heatHeight(rows: number): number {
  return Math.max(150, rows * ROW_PX + AXIS_BOTTOM + 8);
}
export const ROW_PX = 22;

export interface HeatScale {
  colors: string[];
  ticks: ScaleTick[];
}

export function heatScale(h: LayerHeatmap, t: ChartTheme): HeatScale {
  const { min, max } = heatData(h);
  return { colors: t.heat, ticks: scaleTicks(min, max, { log: h.log }) };
}

/** Layer x time heatmap: y = layers in depth order (first layer on top), x = epochs. */
export function heatmapOption(h: LayerHeatmap, t: ChartTheme): EChartsCoreOption {
  const { cells, min, max } = heatData(h);
  const xLabels = h.x.map((x) => String(Math.floor(x) + 1));
  const epochsShown = new Set(xLabels).size;
  const step = Math.max(1, Math.ceil(epochsShown / 12));
  const firstOfEpoch = (i: number) => i === 0 || xLabels[i] !== xLabels[i - 1];
  return {
    ...heatFrame(t, {
      left: Y_LABEL_WIDTH + 12,
      xName: "Epoch",
      xLabels,
      xInterval: (i: number) => firstOfEpoch(i) && (Number(xLabels[i]) - 1) % step === 0,
      yData: h.y,
    }),
    tooltip: {
      ...tooltipStyle(t),
      position: "top",
      formatter: (p: { data: [number, number, number, number] }) => {
        const [xi, yi, , raw] = p.data;
        const x = h.x[xi] ?? 0;
        // x is the position inside the run: epoch ``floor(x) + 1``, ``x - floor(x)`` of the way through.
        const pct = Math.round((x - Math.floor(x)) * 100);
        return `${esc(h.y[yi] ?? "")}<br/>epoch ${Math.floor(x) + 1} (${pct}% in)<br/>${esc(h.label)}: <b>${sci(raw)}</b>`;
      },
    },
    visualMap: heatVisualMap(t, min, max),
    series: heatSeries(t, cells, h.x.length),
  };
}

// -- Curves ------------------------------------------------------------------------------------

type Point = number | null | undefined;

interface Line {
  /** Legend and tooltip name. */
  name: string;
  /** Label at the end of the line (the direct label). */
  short: string;
  color: string;
  data: Point[];
}

/** Loss: training is context (grey), validation is slot 1 of the palette. */
export function lossOption(d: RunDetail, t: ChartTheme): EChartsCoreOption {
  const epochs = d.curves.map((c) => c.epoch);
  return lineOption(
    epochs,
    [
      { name: "Train loss", short: "train", color: t.ink3, data: d.curves.map((c) => c.train_loss) },
      { name: "Validation loss", short: "val", color: t.series[0] ?? t.ink, data: d.curves.map((c) => c.val_loss) },
    ],
    t,
    d.verdict.best_epoch ?? null,
  );
}

export function metricOption(d: RunDetail, t: ChartTheme): EChartsCoreOption {
  return lineOption(
    d.curves.map((c) => c.epoch),
    [
      {
        name: `Validation ${d.metric_name}`,
        short: "val",
        color: t.series[0] ?? t.ink,
        data: d.curves.map((c) => c.val_metric),
      },
    ],
    t,
    d.verdict.best_epoch ?? null,
  );
}

/** The values behind a curve chart, for its table view. */
export function curveRows(d: RunDetail, kind: "loss" | "metric"): { header: string[]; rows: string[][] } {
  const f = (v: Point) => (v == null ? "-" : v.toFixed(4));
  if (kind === "loss") {
    return {
      header: ["Epoch", "Train loss", "Validation loss"],
      rows: d.curves.map((c) => [String(c.epoch), f(c.train_loss), f(c.val_loss)]),
    };
  }
  return {
    header: ["Epoch", `Validation ${d.metric_name}`],
    rows: d.curves.map((c) => [String(c.epoch), f(c.val_metric)]),
  };
}

function lineOption(epochs: number[], lines: Line[], t: ChartTheme, best: number | null): EChartsCoreOption {
  const series = lines.map((l, n) => {
    const pts = epochs.flatMap((e, i) => {
      const v = l.data[i];
      return v == null ? [] : [[e, v] as [number, number]];
    });
    const last = pts.length - 1;
    // Only the last point carries a marker: 8 px, ringed in the colour of the surface.
    const data = pts.map((p, i) =>
      i === last
        ? { value: p, symbol: "circle", symbolSize: 8, itemStyle: { color: l.color, borderColor: t.surface, borderWidth: 2 } }
        : p,
    );
    return {
      type: "line" as const,
      name: l.name,
      data,
      symbol: "none",
      color: l.color,
      itemStyle: { color: l.color },
      lineStyle: { width: 2, color: l.color, join: "round" as const, cap: "round" as const },
      emphasis: { disabled: true },
      endLabel: {
        show: true,
        formatter: l.short,
        color: t.ink2,
        fontFamily: SANS,
        fontSize: 11,
        distance: 10,
      },
      markLine:
        n === 0 && best != null
          ? {
              silent: true,
              symbol: "none",
              animation: false,
              lineStyle: { color: t.ruleStrong, width: 1, type: "solid" as const },
              label: { formatter: "best", color: t.ink2, fontFamily: SANS, fontSize: 11, position: "end" as const, rotate: 0, distance: 4 },
              data: [{ xAxis: best }],
            }
          : undefined,
    };
  });
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 56, right: 52, top: 32, bottom: 40 },
    legend: legendStyle(t),
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      axisPointer: {
        type: "cross",
        lineStyle: { color: t.ruleStrong, width: 1, type: "solid" },
        crossStyle: { color: t.ruleStrong, width: 1, type: "solid" },
        label: { backgroundColor: t.surface2, color: t.ink, fontFamily: MONO, fontSize: 11, borderColor: t.rule, borderWidth: 1 },
      },
      formatter: (ps: { value: [number, number]; marker: string; seriesName: string }[]) => {
        const head = `epoch ${ps[0]?.value[0] ?? ""}`;
        return [head, ...ps.map((p) => `${p.marker} ${esc(p.seriesName)}: <b>${p.value[1].toFixed(4)}</b>`)].join("<br/>");
      },
    },
    xAxis: {
      type: "value",
      name: "Epoch",
      nameLocation: "middle",
      nameGap: 26,
      ...axisName(t),
      min: "dataMin",
      max: "dataMax",
      minInterval: 1,
      axisLabel: axisLabel(t),
      ...axisLine(t),
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      scale: true,
      axisLabel: axisLabel(t),
      ...axisLine(t),
      ...gridLines(t),
    },
    series,
  };
}
