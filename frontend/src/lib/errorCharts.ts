// ECharts options of the Errors tab. Colours follow the system (lib/charts.ts): the first class in
// the accent, the rest in the categorical series, dotted once the six colours are used; chance and
// reference lines in the faint rule colour; the threshold in use in the accent, dashed.
import type { EChartsCoreOption } from "echarts/core";
import {
  SANS,
  axisLabel,
  axisLine,
  axisName,
  esc,
  gridLines,
  legendRows, legendStyle,
  lineOption,
  tooltipStyle,
  type ChartTheme,
  type Line,
} from "./charts";
import { t as tr } from "../i18n";
import { fmtInt } from "./format";
import type { CalibrationResult, CurvesResult, ClassCurves, Evolution, PerClassResult, SubgroupResult } from "./errorsApi";
import type { SubgroupMetric, TrendMetric } from "./errors";

/** Colour and dash of the ``i``-th line of a chart with several classes. */
export function classStyle(i: number, t: ChartTheme): { color: string; dotted: boolean } {
  return { color: t.series[i % t.series.length] ?? t.accent, dotted: i >= t.series.length };
}

interface XY {
  name: string;
  color: string;
  x: number[];
  y: number[];
  dashed?: boolean;
  dotted?: boolean;
  width?: number;
}

const FRAME = { left: 56, right: 20, bottom: 44 };

function unitAxis(t: ChartTheme, name: string, opts: { x: boolean }) {
  return {
    type: "value" as const,
    name,
    min: 0,
    max: 1,
    interval: 0.2,
    ...(opts.x ? { nameLocation: "middle" as const, nameGap: 28 } : { nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13, align: "left" as const } }),
    ...(opts.x ? axisName(t) : {}),
    axisLabel: axisLabel(t, { formatter: (v: number) => v.toFixed(1) }),
    axisLine: { show: false },
    axisTick: { show: false },
    ...gridLines(t),
  };
}

/** Lines over the unit square (ROC, precision-recall): x and y from 0 to 1, with an optional
 * diagonal for chance and an optional point (the operating point). */
function unitLines(
  t: ChartTheme,
  lines: XY[],
  axes: { x: string; y: string },
  opts: { chance?: boolean; point?: { x: number; y: number; label: string } | null } = {},
): EChartsCoreOption {
  const series: Record<string, unknown>[] = lines.map((l) => ({
    type: "line",
    name: l.name,
    data: l.x.map((x, i) => [x, l.y[i]]),
    symbol: "none",
    color: l.color,
    lineStyle: { width: l.width ?? 2.2, color: l.color, type: l.dashed ? [6, 6] : l.dotted ? [2, 4] : "solid", join: "round", cap: "round" },
    emphasis: { disabled: true },
  }));
  if (opts.chance) {
    series.push({
      type: "line",
      name: tr("err.ch.chance"),
      data: [[0, 0], [1, 1]],
      symbol: "none",
      silent: true,
      lineStyle: { width: 1, color: t.ruleStrong, type: [2, 4] },
      emphasis: { disabled: true },
    });
  }
  if (opts.point) {
    series.push({
      type: "scatter",
      name: opts.point.label,
      data: [[opts.point.x, opts.point.y]],
      symbolSize: 13,
      itemStyle: { color: t.accent, borderColor: t.surface, borderWidth: 2.5 },
    });
  }
  const legended = lines.length + (opts.point ? 1 : 0) > 1;
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { ...FRAME, top: legended ? 38 + 20 * legendRows([...lines.map((l) => l.name), ...(opts.point ? [opts.point.label] : [])]) : 28 },
    legend: legended ? { ...legendStyle(t), itemWidth: 18, data: [...lines.map((l) => l.name), ...(opts.point ? [opts.point.label] : [])] } : { show: false },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "item",
      formatter: (p: { seriesName: string; value: [number, number]; marker: string }) =>
        `${p.marker} ${esc(p.seriesName)}<br/>${esc(axes.x)} <b>${p.value[0].toFixed(3)}</b>, ${esc(axes.y)} <b>${p.value[1].toFixed(3)}</b>`,
    },
    xAxis: unitAxis(t, axes.x, { x: true }),
    yAxis: unitAxis(t, axes.y, { x: false }),
    series,
  };
}

function classLines(classes: ClassCurves[], names: string[], kind: "roc" | "pr", micro: ClassCurves | null, t: ChartTheme): XY[] {
  const lines: XY[] = [];
  if (micro) {
    const c = micro[kind];
    lines.push({ name: `micro (${kind === "roc" ? "AUC" : "AP"} ${c.score?.toFixed(3) ?? "-"})`, color: t.ink2, x: c.x, y: c.y, dashed: true, width: 1.6 });
  }
  names.forEach((name) => {
    const found = classes.find((c) => c.name === name);
    if (!found) return;
    const c = found[kind];
    const idx = classes.indexOf(found);
    const st = classStyle(idx, t);
    lines.push({ name: `${name} (${c.score?.toFixed(3) ?? "-"})`, color: st.color, dotted: st.dotted, x: c.x, y: c.y });
  });
  return lines;
}

export function rocOption(r: CurvesResult, names: string[], t: ChartTheme): EChartsCoreOption {
  return unitLines(t, classLines(r.classes, names, "roc", r.micro ?? null, t), { x: tr("err.col.fpr"), y: tr("err.col.tpr") }, { chance: true });
}

export function prOption(r: CurvesResult, names: string[], t: ChartTheme): EChartsCoreOption {
  return unitLines(t, classLines(r.classes, names, "pr", r.micro ?? null, t), { x: tr("err.col.recall"), y: tr("err.col.precision") });
}

/** The ROC curve of one class with the operating point drawn on it. */
export function operatingRocOption(x: number[], y: number[], auc: number | null | undefined, point: number[], thr: number | null | undefined, t: ChartTheme): EChartsCoreOption {
  return unitLines(
    t,
    [{ name: `ROC (AUC ${auc?.toFixed(3) ?? "-"})`, color: t.ink2, x, y, width: 2 }],
    { x: tr("err.op.xAxis"), y: tr("err.col.sensitivity") },
    { chance: true, point: point.length === 2 ? { x: point[0] ?? 0, y: point[1] ?? 0, label: tr("err.op.thr", { t: thr?.toFixed(3) ?? "" }) } : null },
  );
}

/** Macro metrics against the decision threshold, with the best F1 and the threshold in use. */
export function sweepOption(r: CurvesResult, t: ChartTheme): EChartsCoreOption {
  const s = r.sweep;
  if (!s) return {};
  const names: [string, (number | null)[], string][] = [
    [tr("err.col.f1Macro"), s.f1, t.series[0] ?? t.accent],
    [tr("err.col.precision"), s.precision, t.series[1] ?? t.ink2],
    [tr("err.col.sensitivity"), s.sensitivity, t.series[2] ?? t.ink2],
    [tr("err.col.specificity"), s.specificity, t.series[4] ?? t.ink2],
  ];
  const marks = [
    { xAxis: s.best_threshold, lineStyle: { color: t.ink2, type: [3, 4] as number[], width: 1 }, label: { show: true, position: "insideEndTop" as const, color: t.ink2, fontFamily: SANS, fontSize: 13, formatter: tr("err.ch.bestF1", { f1: s.best_f1.toFixed(3), t: s.best_threshold.toFixed(2) }) } },
    ...(r.threshold != null ? [{ xAxis: r.threshold, lineStyle: { color: t.accent, type: "solid" as const, width: 1.5 }, label: { show: false } }] : []),
  ];
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { ...FRAME, top: 44 },
    legend: { ...legendStyle(t), itemWidth: 18 },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: t.ruleStrong, width: 1 } },
      formatter: (ps: { value: [number, number]; marker: string; seriesName: string }[]) =>
        [tr("err.ch.thr", { t: ps[0]?.value[0].toFixed(2) ?? "" }), ...ps.map((p) => `${p.marker} ${esc(p.seriesName)}: <b>${p.value[1].toFixed(3)}</b>`)].join("<br/>"),
    },
    xAxis: { ...unitAxis(t, tr("err.col.threshold"), { x: true }), min: 0, max: 1, interval: 0.1 },
    yAxis: unitAxis(t, "", { x: false }),
    series: names.map(([name, data, color], n) => ({
      type: "line",
      name,
      data: s.thresholds.flatMap((x, i) => (data[i] == null ? [] : [[x, data[i]]])),
      symbol: "none",
      color,
      lineStyle: { width: 2.2, color },
      emphasis: { disabled: true },
      markLine: n === 0 ? { silent: true, symbol: "none", animation: false, data: marks } : undefined,
    })),
  };
}

/** Bars that span their bin, from its lower to its upper edge (a bar series over a value axis does
 * not know how wide a bin is). Data: lower edge, upper edge, height. */
function binBars(t: ChartTheme) {
  return {
    type: "custom" as const,
    itemStyle: { color: t.accent },
    encode: { x: [0, 1], y: 2 },
    renderItem: (_p: unknown, api: CustomApi) => {
      const [x0 = 0, y0 = 0] = api.coord([api.value(0), api.value(2)]);
      const [x1 = 0, y1 = 0] = api.coord([api.value(1), 0]);
      return { type: "rect", shape: { x: x0 + 0.5, y: y0, width: Math.max(1, x1 - x0 - 1), height: y1 - y0 }, style: { fill: t.accent } };
    },
  };
}

/** Reliability diagram: the accuracy of each confidence bin against the diagonal of a perfect model. */
export function reliabilityOption(r: CalibrationResult, t: ChartTheme): EChartsCoreOption {
  const filled = r.bins.filter((b) => b.count > 0 && b.accuracy != null);
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { ...FRAME, top: 60 },
    legend: { ...legendStyle(t), itemWidth: 18 },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "item",
      formatter: (p: { seriesName: string; dataIndex: number }) => {
        const b = filled[p.dataIndex];
        if (p.seriesName !== tr("err.col.accuracy") || !b) return "";
        return tr("err.cal.tipBin", { a: b.lower.toFixed(2), b: b.upper.toFixed(2), acc: (b.accuracy ?? 0).toFixed(3), conf: (b.confidence ?? 0).toFixed(3), n: fmtInt(b.count) });
      },
    },
    xAxis: unitAxis(t, tr("err.cal.confidence"), { x: true }),
    yAxis: unitAxis(t, tr("err.col.accuracy"), { x: false }),
    series: [
      {
        ...binBars(t),
        name: tr("err.col.accuracy"),
        data: filled.map((b) => [b.lower, b.upper, b.accuracy]),
      },
      { type: "line", name: tr("err.cal.perfect"), data: [[0, 0], [1, 1]], itemStyle: { color: t.ink2 }, symbol: "none", silent: true, lineStyle: { width: 1.5, color: t.ink2, type: [4, 4] }, emphasis: { disabled: true } },
    ],
  };
}

/** How many predictions fall in each confidence bin. */
export function confidenceHistogram(r: CalibrationResult, t: ChartTheme): EChartsCoreOption {
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 64, right: 20, top: 28, bottom: 44 },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "item",
      formatter: (p: { dataIndex: number }) => {
        const b = r.bins[p.dataIndex];
        return b ? tr("err.cal.tipCount", { a: b.lower.toFixed(2), b: b.upper.toFixed(2), n: fmtInt(b.count) }) : "";
      },
    },
    xAxis: unitAxis(t, tr("err.cal.confidence"), { x: true }),
    yAxis: {
      type: "value",
      name: tr("err.cal.predictions"),
      nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13, align: "left" },
      axisLabel: axisLabel(t),
      axisLine: { show: false },
      axisTick: { show: false },
      ...gridLines(t),
    },
    series: [
      {
        ...binBars(t),
        data: r.bins.map((b) => [b.lower, b.upper, b.count]),
      },
    ],
  };
}

/** Lines per inspected epoch (macro AUC and AP, ECE and the like): the epoch of the page marked. */
export function evolutionOption(ev: Evolution, names: string[], t: ChartTheme, epoch: number | null | undefined, opts: { hline?: { value: number; label: string } } = {}): EChartsCoreOption {
  const lines: Line[] = names.map((n, i) => ({ name: n, color: classStyle(i, t).color, data: ev.series[n] ?? [] }));
  return lineOption(ev.epochs, lines, t, {
    bestEpoch: epoch ?? null,
    fmt: (v) => v.toFixed(3),
    hline: opts.hline ? { value: opts.hline.value, label: opts.hline.label, color: t.ink2 } : null,
  });
}

/** F1, precision or recall of the chosen classes at each inspected epoch. */
export function trendOption(r: PerClassResult, metric: TrendMetric, names: string[], t: ChartTheme, epoch: number | null | undefined): EChartsCoreOption {
  const lines: Line[] = r.trend
    .filter((l) => names.includes(l.name))
    .map((l) => {
      const st = classStyle(r.trend.findIndex((x) => x.name === l.name), t);
      return { name: l.name, color: st.color, dotted: st.dotted, data: l[metric] };
    });
  return lineOption(r.trend_epochs, lines, t, { bestEpoch: epoch ?? null, fmt: (v) => v.toFixed(3) });
}

/** One metric by group, as points with the interval as a whisker when there is one. */
export function groupOption(r: SubgroupResult, metric: SubgroupMetric, label: string, t: ChartTheme): EChartsCoreOption {
  const ok = r.groups.filter((g) => !g.small && g.metrics[metric] != null);
  const overall = r.overall?.metrics[metric];
  const data = ok.map((g, i) => [i, g.metrics[metric] as number, g.ci?.[metric]?.[0] ?? null, g.ci?.[metric]?.[1] ?? null]);
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 56, right: 20, top: 28, bottom: 52 },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "item",
      formatter: (p: { dataIndex: number }) => {
        const g = ok[p.dataIndex];
        if (!g) return "";
        const ci = g.ci?.[metric];
        const range = ci && ci[0] != null && ci[1] != null ? `<br/>${tr("err.sg.interval", { lo: ci[0].toFixed(3), hi: ci[1].toFixed(3) })}` : "";
        return tr("err.sg.tip", { group: esc(g.group), n: fmtInt(g.n), label: esc(label), value: (g.metrics[metric] ?? 0).toFixed(3), range });
      },
    },
    xAxis: { type: "category", data: ok.map((g) => g.group), axisLabel: axisLabel(t), ...axisLine(t) },
    yAxis: {
      type: "value",
      scale: true,
      name: label,
      nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13, align: "left" },
      axisLabel: axisLabel(t),
      axisLine: { show: false },
      axisTick: { show: false },
      ...gridLines(t),
    },
    series: [
      {
        type: "bar",
        data: ok.map((g) => g.metrics[metric]),
        barMaxWidth: 56,
        itemStyle: { color: t.accent, opacity: 0.85, borderRadius: [4, 4, 0, 0] },
        markLine:
          overall != null
            ? {
                silent: true,
                symbol: "none",
                animation: false,
                lineStyle: { color: t.ink2, type: [4, 4], width: 1.2 },
                label: { show: true, position: "insideEndTop", color: t.ink2, fontFamily: SANS, fontSize: 13, formatter: tr("err.sg.all", { value: overall.toFixed(3) }) },
                data: [{ yAxis: overall }],
              }
            : undefined,
      },
      {
        type: "custom",
        name: tr("err.sg.intervalSeries"),
        silent: true,
        z: 10,
        data,
        encode: { x: 0, y: [1, 2, 3] },
        renderItem: (_p: unknown, api: CustomApi) => {
          const lo = api.value(2);
          const hi = api.value(3);
          if (lo == null || hi == null || Number.isNaN(lo) || Number.isNaN(hi)) return { type: "group", children: [] };
          const [tx = 0, ty = 0] = api.coord([api.value(0), hi]);
          const [bx = 0, by = 0] = api.coord([api.value(0), lo]);
          const w = 8;
          const style = { stroke: t.ink, lineWidth: 1.6 };
          return {
            type: "group",
            children: [
              { type: "line", shape: { x1: tx, y1: ty, x2: bx, y2: by }, style },
              { type: "line", shape: { x1: tx - w, y1: ty, x2: tx + w, y2: ty }, style },
              { type: "line", shape: { x1: bx - w, y1: by, x2: bx + w, y2: by }, style },
            ],
          };
        },
      },
    ],
  };
}

/** The part of ECharts' custom-series API the interval whiskers use. */
interface CustomApi {
  value: (dim: number) => number;
  coord: (v: [number, number]) => number[];
}

/** Probability of each class of one sample at each inspected epoch (true label drawn thick). */
export function trajectoryOption(epochs: number[], lines: { name: string; is_true: boolean; probs: (number | null)[] }[], t: ChartTheme, epoch: number | null | undefined): EChartsCoreOption {
  const base = lineOption(
    epochs,
    lines.map((l, i) => ({ name: l.is_true ? tr("err.smp.true", { name: l.name }) : l.name, color: classStyle(i, t).color, data: l.probs })),
    t,
    { bestEpoch: epoch ?? null, fmt: (v) => v.toFixed(3) },
  ) as { series: { lineStyle: { width: number } }[]; yAxis: Record<string, unknown> };
  base.series.forEach((s, i) => {
    if (lines[i]?.is_true) s.lineStyle.width = 4;
  });
  base.yAxis = { ...base.yAxis, scale: false, min: 0, max: 1 };
  return base as EChartsCoreOption;
}
