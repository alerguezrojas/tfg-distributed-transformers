// Chart options and table twins of the Compare page. Like charts.ts they only build data: the
// drawing is ECharts' (EChart.tsx), the colours come from the theme tokens.
import type { EChartsCoreOption } from "echarts/core";
import { t as tr } from "../i18n";
import type { CompareCurveSet, CompareView, SpeedupView } from "./api";
import { axisLabel, axisLine, axisName, esc, gridLines, SANS, tooltipStyle, type ChartTheme } from "./charts";
import type { TableData } from "../components/ValueTable";

/** Twelve series colours (the comparison takes up to twelve runs). The first four are the system's
 * (`ChartTheme.series`); the rest keep 3:1 against the surface (charts.test.ts checks it). Two
 * runs never rely on colour alone: the legend names them and the tooltip lists every value. */
export const COMPARE_LIGHT = [
  "#2a5ca8", "#c4481a", "#0e86ad", "#3d8f2f", "#b8326a", "#946400",
  "#5a6670", "#7a4a2a", "#0b6b57", "#8c2f2f", "#6a7d12", "#7c5295",
];
export const COMPARE_DARK = [
  "#5b96dc", "#e0703f", "#2fa3c0", "#5aa33c", "#e0609a", "#b98a2c",
  "#a3abb3", "#c99b7a", "#4fb59c", "#e08a8a", "#b4c257", "#b795d1",
];

export function compareColors(dark: boolean): string[] {
  return dark ? COMPARE_DARK : COMPARE_LIGHT;
}

export interface LegendItem {
  name: string;
  color: string;
}

export function legendOf(names: string[], colors: string[], skip: number | null = null): LegendItem[] {
  return names.flatMap((name, i) => (i === skip ? [] : [{ name, color: colors[i % colors.length]! }]));
}

const f3 = (v: number | null | undefined) => (v == null ? "-" : v.toFixed(3));

// -- Curves by epoch ------------------------------------------------------------------------------

function xAxisEpoch(t: ChartTheme) {
  return {
    type: "value" as const,
    name: tr("cmp.chart.epoch"),
    nameLocation: "middle" as const,
    nameGap: 26,
    ...axisName(t),
    min: "dataMin" as const,
    max: "dataMax" as const,
    minInterval: 1,
    axisLabel: axisLabel(t),
    axisLine: { show: false },
    axisTick: { show: false },
    splitLine: { show: false },
  };
}

/** Every series of one metric over the epochs. A seed group is its mean with a band of one
 * standard deviation; with ``diff`` the values are differences against the reference (already
 * subtracted by ``curvesMinusReference``), drawn around a zero line. */
export function curvesOption(
  set: CompareCurveSet,
  names: string[],
  colors: string[],
  t: ChartTheme,
  diff = false,
): EChartsCoreOption {
  const std = new Map<string, number>();
  const series: Record<string, unknown>[] = [];
  set.curves.forEach((c, k) => {
    const color = colors[c.series % colors.length]!;
    const name = names[c.series] ?? tr("cmp.chart.series", { n: c.series + 1 });
    const points = c.epochs.flatMap((e, i) => (c.mean[i] == null ? [] : [[e, c.mean[i]!] as [number, number]]));
    if (c.std) {
      // A band is two stacked lines: the lower edge (invisible) and the width above it.
      const lower = c.epochs.flatMap((e, i) =>
        c.mean[i] == null ? [] : [[e, c.mean[i]! - (c.std![i] ?? 0)] as [number, number]],
      );
      const width = c.epochs.flatMap((e, i) => (c.mean[i] == null ? [] : [[e, 2 * (c.std![i] ?? 0)] as [number, number]]));
      const id = `band-${c.series}`;
      series.push(
        { id: `${id}-lo`, type: "line", stack: id, data: lower, symbol: "none", lineStyle: { width: 0 }, silent: true, z: 1 },
        {
          id: `${id}-hi`,
          type: "line",
          stack: id,
          data: width,
          symbol: "none",
          lineStyle: { width: 0 },
          areaStyle: { color, opacity: 0.16 },
          silent: true,
          z: 1,
        },
      );
      c.epochs.forEach((e, i) => c.std![i] != null && std.set(`${name}|${e}`, c.std![i]!));
    }
    series.push({
      id: `line-${c.series}`,
      type: "line",
      name,
      data: points,
      symbol: "circle",
      symbolSize: 5,
      showSymbol: points.length < 40,
      color,
      itemStyle: { color },
      lineStyle: { width: 2.25, color, join: "round", cap: "round" },
      emphasis: { focus: "series", lineStyle: { width: 3 } },
      z: 3,
      markLine:
        diff && k === 0
          ? {
              silent: true,
              symbol: "none",
              animation: false,
              lineStyle: { color: t.ruleStrong, width: 1, type: "solid" },
              label: { show: false },
              data: [{ yAxis: 0 }],
            }
          : undefined,
    });
  });
  const digits = set.key === "epoch_time" ? 1 : 4;
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 52, right: 24, top: 16, bottom: 40 },
    legend: { show: false },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: t.ruleStrong, width: 1, type: "solid" } },
      formatter: (ps: { seriesId: string; seriesName: string; marker: string; value: [number, number] }[]) => {
        const lines = ps.filter((p) => p.seriesId.startsWith("line-"));
        const head = tr("cmp.chart.epochN", { n: lines[0]?.value[0] ?? "" });
        const sorted = [...lines].sort((a, b) => b.value[1] - a.value[1]);
        return [
          head,
          ...sorted.map((p) => {
            const spread = std.get(`${p.seriesName}|${p.value[0]}`);
            const value = diff ? `${p.value[1] >= 0 ? "+" : ""}${p.value[1].toFixed(digits)}` : p.value[1].toFixed(digits);
            return `${p.marker} ${esc(p.seriesName)}: <b>${value}</b>${spread != null ? ` ± ${spread.toFixed(digits)}` : ""}`;
          }),
        ].join("<br/>");
      },
    },
    xAxis: xAxisEpoch(t),
    yAxis: {
      type: "value",
      scale: true,
      axisLabel: axisLabel(t),
      axisLine: { show: false },
      axisTick: { show: false },
      ...gridLines(t),
    },
    series,
  };
}

/** The values of a curve set: one row per epoch, one column per series ('mean ± std' for a seed group). */
export function curveRows(set: CompareCurveSet, names: string[]): TableData {
  const epochs = [...new Set(set.curves.flatMap((c) => c.epochs))].sort((a, b) => a - b);
  const digits = set.key === "epoch_time" ? 1 : 4;
  const at = (c: CompareCurveSet["curves"][number], e: number) => {
    const i = c.epochs.indexOf(e);
    const v = i < 0 ? null : (c.mean[i] ?? null);
    if (v == null) return "-";
    const s = c.std?.[i];
    return s == null ? v.toFixed(digits) : `${v.toFixed(digits)} ± ${s.toFixed(digits)}`;
  };
  return {
    header: [tr("cmp.chart.epoch"), ...set.curves.map((c) => names[c.series] ?? tr("cmp.chart.series", { n: c.series + 1 }))],
    rows: epochs.map((e) => [String(e), ...set.curves.map((c) => at(c, e))]),
  };
}

// -- Metrics at the best epoch ----------------------------------------------------------------------

export interface MetricsGrid {
  /** Series names, in the order of the columns. */
  names: string[];
  /** One row per metric: its name and one value per series (differences when a reference is chosen). */
  rows: { name: string; values: (number | null)[]; best: number | null }[];
}

/** The metrics matrix, or the differences against the series ``ref`` (then nothing is "best"). */
export function metricsGrid(view: CompareView, names: string[], ref: number | null): MetricsGrid {
  return {
    names,
    rows: view.metrics.map((m) => ({
      name: m.name,
      values: ref == null ? m.values : m.values.map((v) => (v == null || m.values[ref] == null ? null : v - m.values[ref]!)),
      best: ref == null ? m.best : null,
    })),
  };
}

/** One dot per series on each metric's row. */
export function metricsOption(grid: MetricsGrid, colors: string[], t: ChartTheme, diff: boolean): EChartsCoreOption {
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 8, right: 24, top: 12, bottom: 40, containLabel: true },
    legend: { show: false },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "item",
      formatter: (p: { seriesName: string; marker: string; value: [number, string] }) =>
        `${esc(p.value[1])}<br/>${p.marker} ${esc(p.seriesName)}: <b>${diff && p.value[0] >= 0 ? "+" : ""}${p.value[0].toFixed(3)}</b>`,
    },
    xAxis: {
      type: "value",
      scale: true,
      name: diff ? tr("cmp.chart.diffAxis") : tr("cmp.chart.value"),
      nameLocation: "middle",
      nameGap: 26,
      ...axisName(t),
      axisLabel: axisLabel(t),
      axisLine: { show: false },
      axisTick: { show: false },
      ...gridLines(t),
    },
    yAxis: {
      type: "category",
      data: grid.rows.map((r) => r.name),
      inverse: true,
      axisLabel: axisLabel(t),
      ...axisLine(t),
    },
    series: grid.names.map((name, i) => ({
      type: "scatter",
      name,
      symbolSize: 11,
      itemStyle: { color: colors[i % colors.length], borderColor: t.surface, borderWidth: 1.5 },
      emphasis: { scale: 1.3 },
      data: grid.rows.flatMap((r) => (r.values[i] == null ? [] : [[r.values[i]!, r.name]])),
    })),
  };
}

export function metricsRows(grid: MetricsGrid, diff: boolean): TableData {
  const fmt = (v: number | null) => (v == null ? "-" : `${diff && v >= 0 ? "+" : ""}${v.toFixed(3)}`);
  return { header: [tr("cmp.chart.metric"), ...grid.names], rows: grid.rows.map((r) => [r.name, ...r.values.map(fmt)]) };
}

export function metricsHeight(rows: number): number {
  return 90 + 44 * rows;
}

// -- Energy -------------------------------------------------------------------------------------------

export function energyOption(view: CompareView, runNames: string[], t: ChartTheme): EChartsCoreOption {
  const names = view.energy.map((e) => runNames[view.runs.findIndex((r) => r.id === e.run_id)] ?? e.run_id);
  const bar = (name: string, color: string, values: number[]) => ({
    type: "bar",
    name,
    stack: "energy",
    data: values,
    itemStyle: { color },
    barMaxWidth: 22,
  });
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 8, right: 24, top: 36, bottom: 36, containLabel: true },
    legend: { top: 0, left: 0, itemWidth: 12, itemHeight: 12, icon: "rect", textStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13 } },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: t.ruleSoft, opacity: 0.5 } },
      formatter: (ps: { name: string; marker: string; seriesName: string; value: number }[]) =>
        [esc(ps[0]?.name ?? ""), ...ps.map((p) => `${p.marker} ${p.seriesName}: <b>${p.value.toFixed(1)} Wh</b>`)].join("<br/>"),
    },
    xAxis: { type: "value", name: "Wh", nameLocation: "middle", nameGap: 24, ...axisName(t), axisLabel: axisLabel(t), axisLine: { show: false }, axisTick: { show: false }, ...gridLines(t) },
    yAxis: { type: "category", data: names, inverse: true, axisLabel: axisLabel(t), ...axisLine(t) },
    series: [
      bar(tr("cmp.chart.train"), t.series[0] ?? t.accent, view.energy.map((e) => e.train_wh)),
      bar(tr("cmp.chart.eval"), t.series[1] ?? t.valLoss, view.energy.map((e) => e.eval_wh)),
    ],
  };
}

export function energyRows(view: CompareView, runNames: string[]): TableData {
  return {
    header: [tr("cmp.chart.run"), tr("cmp.chart.trainWh"), tr("cmp.chart.evalWh"), tr("cmp.chart.totalWh")],
    rows: view.energy.map((e) => [
      runNames[view.runs.findIndex((r) => r.id === e.run_id)] ?? e.run_id,
      e.train_wh.toFixed(1),
      e.eval_wh.toFixed(1),
      (e.train_wh + e.eval_wh).toFixed(1),
    ]),
  };
}

/** 'Lowest energy: A (12.0 Wh), 2.5x less than B (30.0 Wh).' or null when only one run measured it. */
export function energySentence(view: CompareView, runNames: string[]): string | null {
  const totals = view.energy.map((e) => ({
    name: runNames[view.runs.findIndex((r) => r.id === e.run_id)] ?? e.run_id,
    wh: e.train_wh + e.eval_wh,
  }));
  if (totals.length < 2) return null;
  const best = totals.reduce((a, b) => (b.wh < a.wh ? b : a));
  const worst = totals.reduce((a, b) => (b.wh > a.wh ? b : a));
  if (!(worst.wh > 0) || best === worst || !(best.wh > 0)) return null;
  return tr("cmp.chart.lowestEnergy", {
    best: best.name,
    bestWh: best.wh.toFixed(1),
    ratio: (worst.wh / best.wh).toFixed(1),
    worst: worst.name,
    worstWh: worst.wh.toFixed(1),
  });
}

export function barsHeight(rows: number): number {
  return 90 + 34 * rows;
}

// -- Speedup --------------------------------------------------------------------------------------------

/** Within this distance of 1 a speedup counts as "the same" (as in the Streamlit page). */
export const SAME_SPEED = 0.05;

/** Rows of the speedup, fastest first, with the name of each run. */
export function speedupBars(sv: SpeedupView, view: CompareView, runNames: string[]) {
  return sv.rows
    .map((r) => ({
      ...r,
      name: runNames[view.runs.findIndex((x) => x.id === r.run_id)] ?? r.run_id,
    }))
    .sort((a, b) => (b.speedup ?? -Infinity) - (a.speedup ?? -Infinity));
}

export function speedupOption(bars: ReturnType<typeof speedupBars>, t: ChartTheme): EChartsCoreOption {
  const faster = t.diverging[1] ?? t.accent;
  const slower = t.diverging[5] ?? t.valLoss;
  const colour = (v: number | null) => (v == null || Math.abs(v - 1) < SAME_SPEED ? t.train : v > 1 ? faster : slower);
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 8, right: 56, top: 26, bottom: 36, containLabel: true },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "item",
      formatter: (p: { name: string; value: number }) => `${esc(p.name)}<br/>${tr("cmp.chart.speedupTip")} <b>${p.value.toFixed(2)}x</b>`,
    },
    xAxis: { type: "value", name: tr("cmp.chart.speedupAxis"), nameLocation: "middle", nameGap: 24, ...axisName(t), axisLabel: axisLabel(t), axisLine: { show: false }, axisTick: { show: false }, ...gridLines(t) },
    yAxis: { type: "category", data: bars.map((b) => b.name), inverse: true, axisLabel: axisLabel(t), ...axisLine(t) },
    series: [
      {
        type: "bar",
        barMaxWidth: 22,
        data: bars.map((b) => ({ value: b.speedup ?? 0, itemStyle: { color: colour(b.speedup) } })),
        label: { show: true, position: "right", color: t.ink, fontFamily: SANS, fontSize: 13, formatter: (p: { value: number }) => `${p.value.toFixed(2)}x` },
        markLine: {
          silent: true,
          symbol: "none",
          animation: false,
          lineStyle: { color: t.ink2, width: 1, type: [4, 4] as number[] },
          label: { position: "start", formatter: tr("cmp.chart.baselineMark"), color: t.ink2, fontFamily: SANS, fontSize: 12 },
          data: [{ xAxis: 1 }],
        },
      },
    ],
  };
}

export function speedupRows(bars: ReturnType<typeof speedupBars>): TableData {
  return {
    header: [tr("cmp.chart.run"), tr("cmp.chart.meanEpoch"), tr("cmp.chart.speedup"), tr("cmp.chart.notes")],
    rows: bars.map((b) => [
      b.name,
      (b.mean_epoch_s / 60).toFixed(2),
      b.baseline ? tr("cmp.chart.baselineMark") : b.speedup == null ? "-" : `${b.speedup.toFixed(2)}x`,
      b.notes.join(", "),
    ]),
  };
}

/** Epoch time against the number of workers: the perfect-scaling line and the distributed runs. */
export function scalingOption(sv: SpeedupView, view: CompareView, runNames: string[], colors: string[], t: ChartTheme): EChartsCoreOption {
  const sc = sv.scaling!;
  const labels = sc.workers.map(String);
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 8, right: 24, top: 36, bottom: 44, containLabel: true },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "item",
      formatter: (p: { seriesName: string; marker: string; value: [string, number] }) =>
        `${p.marker} ${esc(p.seriesName)}<br/>${tr("cmp.chart.workersTip", { n: p.value[0] })} <b>${p.value[1].toFixed(2)} min</b> ${tr("cmp.chart.perEpoch")}`,
    },
    xAxis: { type: "category", data: labels, name: tr("cmp.chart.workersAxis"), nameLocation: "middle", nameGap: 28, ...axisName(t), axisLabel: axisLabel(t), ...axisLine(t) },
    yAxis: { type: "value", axisLabel: axisLabel(t), axisLine: { show: false }, axisTick: { show: false }, ...gridLines(t) },
    series: [
      {
        type: "line",
        name: tr("cmp.chart.perfect"),
        data: labels.map((l, i) => [l, sc.theoretical_min[i]!]),
        symbol: "circle",
        symbolSize: 6,
        color: t.ink2,
        itemStyle: { color: t.ink2 },
        lineStyle: { width: 1.5, type: [5, 5] as number[], color: t.ink2 },
      },
      ...sc.points.map((p, i) => ({
        type: "scatter",
        name: runNames[view.runs.findIndex((r) => r.id === p.run_id)] ?? p.run_id,
        data: [[String(p.workers), p.epoch_min]],
        symbolSize: 13,
        itemStyle: { color: colors[(i + 1) % colors.length], borderColor: t.surface, borderWidth: 1.5 },
      })),
    ],
  };
}

export function scalingRows(sv: SpeedupView, view: CompareView, runNames: string[]): TableData {
  const sc = sv.scaling!;
  return {
    header: [tr("cmp.chart.seriesCol"), tr("cmp.chart.workers"), tr("cmp.chart.minPerEpoch")],
    rows: [
      ...sc.workers.map((w, i) => [tr("cmp.chart.perfectN", { n: w }), String(w), sc.theoretical_min[i]!.toFixed(2)]),
      ...sc.points.map((p) => [
        runNames[view.runs.findIndex((r) => r.id === p.run_id)] ?? p.run_id,
        String(p.workers),
        p.epoch_min.toFixed(2),
      ]),
    ],
  };
}

// -- F1 per class -----------------------------------------------------------------------------------------

export function perclassOption(view: CompareView, runNames: string[], t: ChartTheme): EChartsCoreOption {
  const pc = view.perclass!;
  const names = pc.run_ids.map((id) => runNames[view.runs.findIndex((r) => r.id === id)] ?? id);
  const cells = pc.f1.flatMap((row, y) => row.flatMap((v, x) => (v == null ? [] : [[x, y, v]])));
  const red = (hex: string) => parseInt(hex.slice(1, 3), 16);
  const lowIsLight = red(t.heat[0] ?? "#000000") > red(t.heat[t.heat.length - 1] ?? "#000000");
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 8, right: 8, top: 8, bottom: 8, containLabel: true },
    tooltip: {
      ...tooltipStyle(t),
      position: "top",
      formatter: (p: { value: [number, number, number] }) =>
        `${esc(pc.classes[p.value[1]] ?? "")}<br/>${esc(names[p.value[0]] ?? "")}<br/>F1: <b>${p.value[2].toFixed(3)}</b>`,
    },
    visualMap: { show: false, type: "continuous", min: 0, max: 1, dimension: 2, inRange: { color: t.heat } },
    xAxis: {
      type: "category",
      data: names,
      position: "top",
      axisLabel: axisLabel(t, { interval: 0, width: 96, overflow: "break", lineHeight: 15 }),
      ...axisLine(t),
      splitArea: { show: false },
    },
    yAxis: { type: "category", data: pc.classes, inverse: true, axisLabel: axisLabel(t), ...axisLine(t) },
    series: [
      {
        type: "heatmap",
        data: cells,
        progressive: 0,
        itemStyle: { borderColor: t.surface, borderWidth: 2 },
        label: {
          show: true,
          fontFamily: SANS,
          fontSize: 12,
          // Text that reads on the cell: the ramp's dark end takes the surface colour.
          rich: {
            onDark: { color: t.surface, fontFamily: SANS, fontSize: 12 },
            onLight: { color: t.ink, fontFamily: SANS, fontSize: 12 },
          },
          formatter: (p: { value: [number, number, number] }) => {
            const darkCell = lowIsLight ? p.value[2] > 0.5 : p.value[2] < 0.5;
            return `{${darkCell ? "onDark" : "onLight"}|${p.value[2].toFixed(2)}}`;
          },
        },
        emphasis: { itemStyle: { borderColor: t.ink, borderWidth: 1 } },
      },
    ],
  };
}

export function perclassRows(view: CompareView, runNames: string[]): TableData {
  const pc = view.perclass!;
  return {
    header: [tr("cmp.chart.class"), ...pc.run_ids.map((id) => runNames[view.runs.findIndex((r) => r.id === id)] ?? id)],
    rows: pc.classes.map((c, i) => [c, ...pc.f1[i]!.map(f3)]),
  };
}

export function perclassHeight(view: CompareView): number {
  return Math.max(220, 72 + 30 * (view.perclass?.classes.length ?? 0));
}
