import type { EChartsCoreOption } from "echarts/core";
import { t as tr } from "../i18n";
import type { LayerHeatmap, MetricSeries, RunDetail } from "./api";
import { blockName } from "./blocks";
import { fmtInt } from "./format";

export const SANS = '"Inter Variable", Inter, "Archivo Variable", ui-sans-serif, system-ui, sans-serif';

export type TintName = "metric" | "loss";
export interface Tint {
  bg: string;
  ink: string;
  ink2: string;
  rule: string;
  data: string;
}

/** Colours of the charts. Canvas cannot read CSS variables, so they repeat the tokens of
 * src/index.css (charts.test.ts checks that they stay equal). */
export interface ChartTheme {
  ink: string;
  ink2: string;
  ink3: string;
  rule: string;
  ruleSoft: string;
  ruleStrong: string;
  surface: string;
  surface2: string;
  accent: string;
  /** Validation loss (eosin) and training (grey): the curves of the Loss tab. */
  valLoss: string;
  train: string;
  /** Categorical series, in the fixed order of the system: validation, test, then the rest. */
  series: string[];
  /** The tinted cards: ground, text and data, second text, and lines. */
  tints: Record<TintName, Tint>;
  /** Sequential single-hue ramp, low to high (in dark the light end is "more"). */
  heat: string[];
  /** Diverging blue (lower) to orange (higher) around a neutral grey. */
  diverging: string[];
}

export const LIGHT: ChartTheme = {
  ink: "#17191c",
  ink2: "#5e6167",
  ink3: "#5e6167",
  rule: "#dededf",
  ruleSoft: "#e4e4e6",
  ruleStrong: "#b3b5ba",
  surface: "#f2f2f3",
  surface2: "#e6e6e9",
  accent: "#174d80",
  valLoss: "#8f3d22",
  train: "#83858b",
  series: ["#174d80", "#c4481a", "#0e86ad", "#3d8f2f", "#b8326a", "#946400"],
  tints: {
    metric: { bg: "#e9f1fe", ink: "#174d80", ink2: "#476b93", rule: "#d3e0f1", data: "#174d80" },
    loss: { bg: "#fbe1d1", ink: "#5d2a1a", ink2: "#7d4b39", rule: "#ecccba", data: "#5d2a1a" },
  },
  heat: ["#e9eef6", "#cbdaec", "#9fbbdb", "#6b94c0", "#3d6fa3", "#174d80", "#0b2c4d"],
  diverging: ["#0b2c4d", "#174d80", "#9fbbdb", "#ebebed", "#efbc9d", "#cc6330", "#86310b"],
};

export const DARK: ChartTheme = {
  ink: "#f7f8f8",
  ink2: "#8f949d",
  ink3: "#8f949d",
  rule: "#23252a",
  ruleSoft: "#1c1e22",
  ruleStrong: "#4a4e55",
  surface: "#0f1011",
  surface2: "#1c1d20",
  accent: "#9a9cf9",
  valLoss: "#eb6a62",
  train: "#85888f",
  series: ["#8386f5", "#e0703f", "#2fa3c0", "#5aa33c", "#e0609a", "#b98a2c"],
  tints: {
    metric: { bg: "#0f1011", ink: "#f7f8f8", ink2: "#8f949d", rule: "#23252a", data: "#9a9cf9" },
    loss: { bg: "#0f1011", ink: "#f7f8f8", ink2: "#8f949d", rule: "#23252a", data: "#eb6a62" },
  },
  heat: ["#1b1d26", "#262d4b", "#37447a", "#5468b4", "#7f97ee", "#b0c0fa", "#e8edff"],
  diverging: ["#b0c0fa", "#5468b4", "#262d4b", "#292a2d", "#63321c", "#cc6330", "#f2b391"],
};

export function themeFor(dark: boolean): ChartTheme {
  return dark ? DARK : LIGHT;
}

/** The theme of a chart drawn on a tinted card: every colour is a step of the card's hue. */
export function tintTheme(t: ChartTheme, name: TintName): ChartTheme {
  const { bg, ink, ink2, rule, data } = t.tints[name];
  return { ...t, ink, ink2, ink3: ink2, rule, ruleSoft: rule, ruleStrong: ink2, surface: bg, surface2: rule, accent: data, valLoss: data, train: ink2 };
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

/** Tooltip: surface background, thin border. */
export function tooltipStyle(t: ChartTheme) {
  return {
    backgroundColor: t.surface,
    borderColor: t.rule,
    borderWidth: 1,
    padding: [8, 12],
    textStyle: { color: t.ink, fontFamily: SANS, fontSize: 12 },
    extraCssText: "box-shadow:0 4px 16px rgba(0,0,0,.12);border-radius:8px;",
  };
}

/** A tick of a value axis in the number format of the page; a category label stays as it is. */
export function axisTick(v: unknown): string {
  return typeof v === "number" ? fmtInt(v, 10) : String(v);
}

/** Axis text: 12 px in ink-2, narrow. */
export function axisLabel(t: ChartTheme, extra: Record<string, unknown> = {}) {
  return { color: t.ink2, fontFamily: SANS, fontSize: 12, formatter: axisTick, ...extra };
}

export function axisName(t: ChartTheme) {
  return { nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 12 } };
}

/** Axis line and ticks in rule-strong. */
export function axisLine(t: ChartTheme) {
  return { axisLine: { lineStyle: { color: t.ruleStrong } }, axisTick: { lineStyle: { color: t.ruleStrong } } };
}

/** Horizontal grid lines: 1 px, almost invisible (rule-soft). */
export function gridLines(t: ChartTheme) {
  return { splitLine: { show: true, lineStyle: { color: t.ruleSoft, width: 1, type: "solid" as const } } };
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

/** Rows the legend takes in a chart half a page wide: the names decide it, not how many there are. */
export function legendRows(names: string[], width = 440): number {
  let rows = 1;
  let x = 0;
  for (const n of names) {
    const w = 18 + 5 + 6.6 * n.length;
    if (x > 0 && x + w > width) {
      rows += 1;
      x = 0;
    }
    x += w + 16;
  }
  return rows;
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
      data: opts.yData.map(blockName),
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
      xName: tr("chart.epoch"),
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
        return `${esc(blockName(h.y[yi] ?? ""))}<br/>${tr("chart.heatTip", { epoch: Math.floor(x) + 1, pct })}<br/>${esc(h.label)}: <b>${sci(raw)}</b>`;
      },
    },
    visualMap: heatVisualMap(t, min, max),
    series: heatSeries(t, cells, h.x.length),
  };
}

// -- Curves ------------------------------------------------------------------------------------

type Point = number | null | undefined;

export interface Line {
  /** Legend and tooltip name. */
  name: string;
  color: string;
  data: Point[];
  /** Training is drawn dashed. */
  dashed?: boolean;
  /** Dotted, for a second round of the same colours when a chart has many series. */
  dotted?: boolean;
}

export interface CurveMarks {
  /** The best epoch and its value, drawn as a ringed point with the value above it. */
  best?: { epoch: number; value: number } | null;
  /** Epochs (inclusive) shaded where the validation loss rises. */
  shade?: [number, number] | null;
  /** The best epoch as a thin vertical line only (charts that have no value to ring). */
  bestEpoch?: number | null;
  /** A horizontal reference line (the held-out test value), dashed, with its label. */
  hline?: { value: number; label: string; color: string } | null;
  /** Logarithmic value axis (learning rate). */
  log?: boolean;
  /** Value axis name and how the tooltip writes a value (default: four decimals). */
  yName?: string;
  fmt?: (v: number) => string;
}

/** First epoch of the shaded stretch of the Loss tab, or ``null`` when it must not be drawn.
 * The shade only appears when the verdict itself reports the validation loss rising: the server
 * sends the epoch it names (``verdict.loss_rise_from``, the same in every language). That epoch
 * must be one of the curve's and the validation loss must really end above its value there;
 * otherwise it is not drawn (a shade that the data do not back would say more than the verdict).
 * The stretch runs to the last epoch. */
export function lossShadeFrom(d: Pick<RunDetail, "curves" | "verdict">): number | null {
  const epoch = d.verdict.loss_rise_from;
  if (epoch == null) return null;
  const known = d.curves.filter((c) => c.val_loss != null);
  const start = known.find((c) => c.epoch === epoch)?.val_loss;
  const end = known[known.length - 1];
  if (start == null || !end || end.epoch <= epoch || (end.val_loss ?? 0) <= start) return null;
  return epoch;
}

/** Loss: training is context (grey, dashed), validation is pink. ``shade`` marks the epochs from
 * which the validation loss rises (see :func:`lossShadeFrom`). */
export function lossOption(d: RunDetail, t: ChartTheme, shade: number | null = null): EChartsCoreOption {
  const epochs = d.curves.map((c) => c.epoch);
  const last = epochs[epochs.length - 1];
  return lineOption(
    epochs,
    [
      { name: tr("chart.validation"), color: t.valLoss, data: d.curves.map((c) => c.val_loss) },
      { name: tr("chart.train"), color: t.train, data: d.curves.map((c) => c.train_loss), dashed: true },
    ],
    t,
    { shade: shade != null && last != null ? [shade, last] : null },
  );
}

/** The main validation metric, with its best epoch marked. */
export function metricOption(d: RunDetail, t: ChartTheme): EChartsCoreOption {
  const best = d.verdict.best_epoch;
  const value = d.curves.find((c) => c.epoch === best)?.val_metric;
  return lineOption(
    d.curves.map((c) => c.epoch),
    [{ name: tr("kpi.validation", { metric: d.metric_name }), color: t.accent, data: d.curves.map((c) => c.val_metric) }],
    t,
    { best: best != null && value != null ? { epoch: best, value } : null },
  );
}

/** Another validation metric of the epoch table (AUC...), drawn like the main one: the value at
 * the best epoch of the run is marked. */
export function seriesOption(d: RunDetail, s: MetricSeries, t: ChartTheme): EChartsCoreOption {
  const best = d.verdict.best_epoch;
  const at = d.curves.findIndex((c) => c.epoch === best);
  const value = at >= 0 ? s.values[at] : null;
  return lineOption(
    d.curves.map((c) => c.epoch),
    [{ name: tr("kpi.validation", { metric: s.label }), color: t.accent, data: s.values }],
    t,
    { best: best != null && value != null ? { epoch: best, value } : null },
  );
}

/** The values behind :func:`seriesOption`, for its table view. */
export function seriesRows(d: RunDetail, s: MetricSeries): { header: string[]; rows: string[][] } {
  return {
    header: [tr("chart.epoch"), tr("kpi.validation", { metric: s.label })],
    rows: d.curves.map((c, i) => [String(c.epoch), s.values[i]?.toFixed(4) ?? "-"]),
  };
}

/** The values behind a curve chart, for its table view. */
export function curveRows(d: RunDetail, kind: "loss" | "metric"): { header: string[]; rows: string[][] } {
  const f = (v: Point) => (v == null ? "-" : v.toFixed(4));
  if (kind === "loss") {
    return {
      header: [tr("chart.epoch"), tr("chart.trainLoss"), tr("chart.valLoss")],
      rows: d.curves.map((c) => [String(c.epoch), f(c.train_loss), f(c.val_loss)]),
    };
  }
  return {
    header: [tr("chart.epoch"), tr("kpi.validation", { metric: d.metric_name })],
    rows: d.curves.map((c) => [String(c.epoch), f(c.val_metric)]),
  };
}

export function lineOption(epochs: number[], lines: Line[], t: ChartTheme, marks: CurveMarks = {}): EChartsCoreOption {
  const { best, shade, bestEpoch, hline, log, yName, fmt = (v: number) => v.toFixed(4) } = marks;
  const bestX = best?.epoch ?? bestEpoch ?? null;
  const series = lines.map((l, n) => ({
    type: "line" as const,
    name: l.name,
    data: epochs.flatMap((e, i) => {
      const v = l.data[i];
      return v == null ? [] : [[e, v] as [number, number]];
    }),
    symbol: "none",
    color: l.color,
    itemStyle: { color: l.color },
    lineStyle: {
      width: 2,
      color: l.color,
      type: l.dashed ? ([6, 6] as number[]) : l.dotted ? ([2, 4] as number[]) : ("solid" as const),
      join: "round" as const,
      cap: "round" as const,
    },
    emphasis: { disabled: true },
    markPoint:
      n === 0 && best
        ? {
            silent: true,
            animation: false,
            symbol: "circle",
            symbolSize: 10,
            itemStyle: { color: l.color, borderColor: t.surface, borderWidth: 2 },
            label: {
              show: true,
              position: "top" as const,
              distance: 6,
              color: t.ink,
              // A plate of the surface colour keeps the value legible where another line crosses it.
              backgroundColor: t.surface,
              padding: [1, 4],
              borderRadius: 2,
              fontFamily: SANS,
              fontSize: 13,
              fontWeight: 600,
              formatter: best.value.toFixed(3),
            },
            data: [{ coord: [best.epoch, best.value] }],
          }
        : undefined,
    markLine:
      n === 0 && (bestX != null || hline)
        ? {
            silent: true,
            symbol: "none",
            animation: false,
            lineStyle: { color: l.color, opacity: 0.3, width: 1, type: [3, 4] as number[] },
            label: { show: false },
            data: [
              ...(bestX != null ? [{ xAxis: bestX }] : []),
              ...(hline
                ? [
                    {
                      yAxis: hline.value,
                      lineStyle: { color: hline.color, opacity: 1, width: 1.5, type: [6, 4] as number[] },
                      label: {
                        show: true,
                        position: "insideEndTop" as const,
                        color: hline.color,
                        fontFamily: SANS,
                        fontSize: 12,
                        formatter: hline.label,
                      },
                    },
                  ]
                : []),
            ],
          }
        : undefined,
    markArea:
      n === 0 && shade
        ? {
            silent: true,
            animation: false,
            itemStyle: { color: t.valLoss, opacity: 0.07 },
            data: [[{ xAxis: shade[0] }, { xAxis: shade[1] }]],
          }
        : undefined,
  }));
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    // Room for each row of the legend and, under it, for the name of the axis.
    grid: { left: 52, right: 24, top: lines.length > 1 ? 20 + 20 * legendRows(lines.map((l) => l.name)) + (yName ? 18 : 0) : 28, bottom: 40 },
    legend: lines.length > 1 ? { ...legendStyle(t), itemWidth: 18, itemHeight: 3 } : { show: false },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: t.ruleStrong, width: 1, type: "solid" } },
      formatter: (ps: { value: [number, number]; marker: string; seriesName: string }[]) => {
        const head = tr("chart.epochN", { n: ps[0]?.value[0] ?? "" });
        return [head, ...ps.map((p) => `${p.marker} ${esc(p.seriesName)}: <b>${fmt(p.value[1])}</b>`)].join("<br/>");
      },
    },
    xAxis: {
      type: "value",
      name: tr("chart.epoch"),
      nameLocation: "middle",
      nameGap: 26,
      ...axisName(t),
      min: "dataMin",
      max: "dataMax",
      minInterval: 1,
      axisLabel: axisLabel(t),
      axisLine: { show: false },
      axisTick: { show: false },
      splitLine: { show: false },
    },
    yAxis: {
      type: log ? "log" : "value",
      scale: true,
      name: yName,
      nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 12, align: "left" },
      axisLabel: axisLabel(t, log ? { formatter: (v: number) => fmtValue(v, 1) } : {}),
      axisLine: { show: false },
      axisTick: { show: false },
      ...gridLines(t),
    },
    series,
  };
}
