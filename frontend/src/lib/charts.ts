import type { EChartsCoreOption } from "echarts/core";
import { t as tr } from "../i18n";
import type { LayerHeatmap, MetricSeries, RunDetail } from "./api";

export const SANS = '"Geist Variable", ui-sans-serif, system-ui, sans-serif';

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
  /** Validation loss (pink) and training (grey): the curves of the Loss tab. */
  valLoss: string;
  train: string;
  /** Categorical series, in the fixed order of the system: validation, test, then the rest. */
  series: string[];
  /** Sequential single-hue ramp, low to high (in dark the light end is "more"). */
  heat: string[];
  /** Diverging violet (lower) to orange (higher) around a neutral grey. */
  diverging: string[];
}

export const LIGHT: ChartTheme = {
  ink: "#1d1d1f",
  ink2: "#6e6e73",
  ink3: "#6e6e73",
  rule: "#e3e3e8",
  ruleSoft: "#ededf0",
  ruleStrong: "#c9c9d2",
  surface: "#ffffff",
  surface2: "#f2f2f5",
  accent: "#4c3fb0",
  valLoss: "#d2557f",
  train: "#8e90a0",
  series: ["#4c3fb0", "#c2410c", "#1f7a4d", "#d2557f", "#0e7490", "#a16207"],
  heat: ["#f1effb", "#d9d4f5", "#b9b0f2", "#8e80e0", "#6a5bcb", "#4c3fb0", "#2c2470"],
  diverging: ["#2c2470", "#4c3fb0", "#b9b0f2", "#efeef2", "#f2b79a", "#d9692f", "#a33a0b"],
};

export const DARK: ChartTheme = {
  ink: "#edebf5",
  ink2: "#a9a5bd",
  ink3: "#a9a5bd",
  rule: "#2a2735",
  ruleSoft: "#221f2c",
  ruleStrong: "#3d394d",
  surface: "#18161f",
  surface2: "#211f2b",
  accent: "#a99df2",
  valLoss: "#ea7fa3",
  train: "#8f91a6",
  series: ["#a99df2", "#f0885a", "#5fcb93", "#ea7fa3", "#56c2d6", "#e0b35a"],
  heat: ["#241f3a", "#352c6e", "#4c3fb0", "#7c6fe0", "#a99df2", "#d4cef9", "#f2efff"],
  diverging: ["#c6bef8", "#7c6fe0", "#3a3270", "#34323c", "#6e3a22", "#d9692f", "#f7b394"],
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

/** Tooltip: surface background, rule border, Geist, the faintest shadow. */
export function tooltipStyle(t: ChartTheme) {
  return {
    backgroundColor: t.surface,
    borderColor: t.rule,
    borderWidth: 1,
    padding: [6, 8],
    textStyle: { color: t.ink, fontFamily: SANS, fontSize: 13 },
    extraCssText: "box-shadow:0 1px 3px rgba(0,0,0,.14);border-radius:12px;",
  };
}

/** Axis text: 13 px Geist in ink-2. */
export function axisLabel(t: ChartTheme, extra: Record<string, unknown> = {}) {
  return { color: t.ink2, fontFamily: SANS, fontSize: 13, ...extra };
}

export function axisName(t: ChartTheme) {
  return { nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13 } };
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
    textStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13 },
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
        return `${esc(h.y[yi] ?? "")}<br/>${tr("chart.heatTip", { epoch: Math.floor(x) + 1, pct })}<br/>${esc(h.label)}: <b>${sci(raw)}</b>`;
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
 * The shade only appears when the verdict itself reports the validation loss rising: a problem
 * whose text speaks of the validation loss (or of overfitting) and names an epoch ("from epoch
 * 9", "since epoch 2", "at epoch 10"). That epoch must be one of the curve's and the validation
 * loss must really end above its value there; otherwise it is not drawn (a shade that the data
 * do not back would say more than the verdict). The stretch runs to the last epoch. */
export function lossShadeFrom(d: Pick<RunDetail, "curves" | "verdict">): number | null {
  // The server writes its verdict in the language of the request: English or Spanish phrases.
  const talksAboutLoss = /\b(val(?:idation)?\s+loss|overfitting|pérdida de validación|sobreajuste)/i;
  const epochOf = /\b(?:from|since|at|desde|en)\s+(?:la\s+)?(?:epoch|época)\s+(\d+)/i;
  for (const text of d.verdict.problems) {
    if (!talksAboutLoss.test(text)) continue;
    const epoch = Number(epochOf.exec(text)?.[1]);
    if (!Number.isFinite(epoch)) continue;
    const known = d.curves.filter((c) => c.val_loss != null);
    const start = known.find((c) => c.epoch === epoch)?.val_loss;
    const end = known[known.length - 1];
    if (start == null || !end || end.epoch <= epoch || (end.val_loss ?? 0) <= start) continue;
    return epoch;
  }
  return null;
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
      width: 2.5,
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
            symbolSize: 12,
            itemStyle: { color: l.color, borderColor: t.surface, borderWidth: 2.5 },
            label: {
              show: true,
              position: "top" as const,
              distance: 6,
              color: t.ink,
              // A plate of the surface colour keeps the value legible where another line crosses it.
              backgroundColor: t.surface,
              padding: [1, 4],
              borderRadius: 4,
              fontFamily: SANS,
              fontSize: 14,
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
                        fontSize: 13,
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
    // The legend wraps to a new row every three names: leave room for each row.
    grid: { left: 52, right: 24, top: lines.length > 1 ? 40 + 24 * Math.floor((lines.length - 1) / 3) : 28, bottom: 40 },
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
      nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13, align: "left" },
      axisLabel: axisLabel(t, log ? { formatter: (v: number) => fmtValue(v, 1) } : {}),
      axisLine: { show: false },
      axisTick: { show: false },
      ...gridLines(t),
    },
    series,
  };
}
