// Logic and ECharts options of the monitor views of "Inside the model": embeddings, data
// cartography (dynamics) and the Grad-CAM strip. Every number comes from the API
// (src/api/monitor_views.py); only grouping, colour and layout live here.
import type { EChartsCoreOption } from "echarts/core";
import { t as tr } from "../i18n";
import type { CamEvolution, DynamicsSample, DynamicsView, EmbeddingPoint, EmbeddingView } from "./api";
import { SANS, axisLabel, axisLine, axisName, esc, gridLines, legendStyle, tooltipStyle, type ChartTheme } from "./charts";
import type { TableData } from "../components/ValueTable";

export type ColourBy = "true" | "pred" | "outcome";
export type DynColour = "region" | "correct";
export type Region = "easy" | "ambiguous" | "hard";
export const REGIONS: readonly Region[] = ["hard", "ambiguous", "easy"];

/** Most samples of a region listed with their thumbnail. */
export const MAX_REGION_SAMPLES = 24;

const SYMBOLS = ["circle", "rect", "triangle", "diamond"] as const;

/** Colour of the ``i``-th category; past the six colours of the system the symbol changes. */
export function categoryStyle(i: number, t: ChartTheme): { color: string; symbol: (typeof SYMBOLS)[number] } {
  return { color: t.series[i % t.series.length] ?? t.accent, symbol: SYMBOLS[Math.floor(i / t.series.length) % SYMBOLS.length] ?? "circle" };
}

const GOOD = (t: ChartTheme) => t.series[2] ?? t.accent;
const BAD = (t: ChartTheme) => t.series[3] ?? t.valLoss;
const WARN = (t: ChartTheme) => t.series[5] ?? t.accent;
const NEUTRAL = (t: ChartTheme) => t.train;

/** Colour of a region of the cartography: hard in pink, ambiguous in amber, easy in green. */
export const regionColour = (r: Region, t: ChartTheme): string => (r === "hard" ? BAD(t) : r === "ambiguous" ? WARN(t) : GOOD(t));

export const regionLabel = (r: Region): string => tr(`dyn.region.${r}` as const);

// -- Embeddings ---------------------------------------------------------------------------------

export interface PointGroup {
  key: string;
  label: string;
  color: string;
  symbol: string;
  points: EmbeddingPoint[];
}

/** The points split by what colours them: true class, predicted class or right/wrong. Class groups
 * follow the order of ``classes`` (the same colour in both views), then "multiple" and "none". */
export function embeddingGroups(view: Pick<EmbeddingView, "points" | "classes">, by: ColourBy, t: ChartTheme): PointGroup[] {
  if (by === "outcome") {
    return [
      { key: "right", label: tr("emb.right"), color: GOOD(t), symbol: "circle", points: view.points.filter((p) => p.correct) },
      { key: "wrong", label: tr("emb.wrong"), color: BAD(t), symbol: "circle", points: view.points.filter((p) => !p.correct) },
    ].filter((g) => g.points.length > 0);
  }
  const keyOf = (p: EmbeddingPoint) => (by === "true" ? p.true_group : p.pred_group);
  const order = [...view.classes, "multiple", "none"];
  const keys = [...new Set(view.points.map(keyOf))].sort((a, b) => {
    const ia = order.indexOf(a);
    const ib = order.indexOf(b);
    return (ia < 0 ? order.length : ia) - (ib < 0 ? order.length : ib) || a.localeCompare(b);
  });
  return keys.map((key, i) => {
    const special = key === "multiple" || key === "none";
    const style = special ? { color: NEUTRAL(t), symbol: "circle" as const } : categoryStyle(view.classes.indexOf(key) >= 0 ? view.classes.indexOf(key) : i, t);
    const label = key === "multiple" ? tr("emb.multiple") : key === "none" ? tr("emb.noLabel") : key;
    return { key, label, color: style.color, symbol: style.symbol, points: view.points.filter((p) => keyOf(p) === key) };
  });
}

function pointTip(p: EmbeddingPoint): string {
  return `#${p.pos}<br/>${esc(tr("emb.tipTrue", { name: p.true }))}<br/>${esc(tr("emb.tipPred", { name: p.pred }))}`;
}

function valueAxis(t: ChartTheme, name: string, opts: { x: boolean; min?: number; max?: number }) {
  return {
    type: "value" as const,
    name,
    scale: true,
    ...(opts.min != null ? { min: opts.min } : {}),
    ...(opts.max != null ? { max: opts.max } : {}),
    ...(opts.x ? { nameLocation: "middle" as const, nameGap: 28, ...axisName(t) } : { nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13, align: "left" as const } }),
    axisLabel: axisLabel(t),
    axisLine: { show: false },
    axisTick: { show: false },
    ...gridLines(t),
  };
}

/** The 2-D projection as a scatter, one series per colour group. */
export function embeddingOption(view: Pick<EmbeddingView, "points" | "classes">, by: ColourBy, t: ChartTheme): EChartsCoreOption {
  const groups = embeddingGroups(view, by, t);
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 52, right: 16, top: 56, bottom: 44 },
    legend: { ...legendStyle(t), itemWidth: 10, itemHeight: 10, icon: "circle" },
    tooltip: { ...tooltipStyle(t), trigger: "item", formatter: (p: { data: { tip: string } }) => p.data.tip },
    xAxis: valueAxis(t, tr("emb.axisX"), { x: true }),
    yAxis: valueAxis(t, tr("emb.axisY"), { x: false }),
    series: groups.map((g) => ({
      type: "scatter",
      name: g.label,
      symbol: g.symbol,
      symbolSize: 8,
      itemStyle: { color: g.color, opacity: 0.85, borderColor: t.surface, borderWidth: 0.5 },
      emphasis: { scale: 1.4 },
      data: g.points.map((p) => ({ value: [p.x, p.y], tip: pointTip(p) })),
    })),
  };
}

export function embeddingRows(view: Pick<EmbeddingView, "points">): TableData {
  return {
    header: [tr("emb.col.sample"), tr("emb.col.x"), tr("emb.col.y"), tr("emb.col.true"), tr("emb.col.pred"), tr("emb.col.outcome")],
    rows: view.points.map((p) => [String(p.pos), p.x.toFixed(4), p.y.toFixed(4), p.true, p.pred, tr(p.correct ? "emb.right" : "emb.wrong")]),
  };
}

// -- Data cartography ---------------------------------------------------------------------------

/** The samples of one region, least confident first (the hardest on top). */
export function regionSamples(samples: DynamicsSample[], region: Region): DynamicsSample[] {
  return samples.filter((s) => s.region === region).sort((a, b) => a.confidence - b.confidence || a.pos - b.pos);
}

function sampleTip(s: DynamicsSample): string {
  return [
    `#${s.pos}`,
    esc(tr("emb.tipTrue", { name: s.true })),
    esc(tr("emb.tipPred", { name: s.pred })),
    esc(tr("dyn.tipConfidence", { v: s.confidence.toFixed(2) })),
    esc(tr("dyn.tipVariability", { v: s.variability.toFixed(2) })),
    esc(tr("dyn.tipCorrect", { pct: Math.round(100 * s.correctness) })),
  ].join("<br/>");
}

/** Confidence against variability (Swayamdipta et al., 2020), coloured by region or by the share
 * of epochs in which the sample was right. */
export function cartographyOption(view: Pick<DynamicsView, "samples">, by: DynColour, t: ChartTheme): EChartsCoreOption {
  const frame = {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    tooltip: { ...tooltipStyle(t), trigger: "item", formatter: (p: { data: { tip: string } }) => p.data.tip },
    xAxis: valueAxis(t, tr("dyn.axisX"), { x: true, min: 0 }),
    yAxis: valueAxis(t, tr("dyn.axisY"), { x: false, min: 0, max: 1 }),
  };
  if (by === "region") {
    return {
      ...frame,
      grid: { left: 52, right: 16, top: 56, bottom: 44 },
      legend: { ...legendStyle(t), itemWidth: 10, itemHeight: 10, icon: "circle" },
      series: REGIONS.map((r) => ({
        type: "scatter",
        name: regionLabel(r),
        symbolSize: 8,
        itemStyle: { color: regionColour(r, t), opacity: 0.8, borderColor: t.surface, borderWidth: 0.5 },
        emphasis: { scale: 1.4 },
        data: view.samples.filter((s) => s.region === r).map((s) => ({ value: [s.variability, s.confidence], tip: sampleTip(s) })),
      })),
    };
  }
  return {
    ...frame,
    grid: { left: 52, right: 84, top: 32, bottom: 44 },
    visualMap: {
      type: "continuous",
      dimension: 2,
      min: 0,
      max: 1,
      right: 0,
      top: 32,
      itemHeight: 140,
      text: [tr("dyn.always"), tr("dyn.never")],
      inRange: { color: [BAD(t), GOOD(t)] },
      textStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13 },
    },
    series: [
      {
        type: "scatter",
        name: tr("dyn.byCorrect"),
        symbolSize: 8,
        itemStyle: { opacity: 0.85 },
        emphasis: { scale: 1.4 },
        data: view.samples.map((s) => ({ value: [s.variability, s.confidence, s.correctness], tip: sampleTip(s) })),
      },
    ],
  };
}

export function cartographyRows(view: Pick<DynamicsView, "samples">): TableData {
  return {
    header: [tr("emb.col.sample"), tr("emb.col.true"), tr("emb.col.pred"), tr("dyn.col.confidence"), tr("dyn.col.variability"), tr("dyn.col.correct"), tr("dyn.col.region")],
    rows: view.samples.map((s) => [
      String(s.pos),
      s.true,
      s.pred,
      s.confidence.toFixed(3),
      s.variability.toFixed(3),
      s.correctness.toFixed(3),
      regionLabel(s.region as Region),
    ]),
  };
}

/** Samples that go from right to wrong and back at each inspected epoch, as grouped bars. */
export function flipsOption(view: Pick<DynamicsView, "flips">, t: ChartTheme): EChartsCoreOption {
  const bar = (name: string, color: string, values: number[]) => ({
    type: "bar",
    name,
    data: values,
    itemStyle: { color, borderRadius: [3, 3, 0, 0] },
    barMaxWidth: 22,
    emphasis: { disabled: true },
  });
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 52, right: 16, top: 56, bottom: 40 },
    legend: { ...legendStyle(t), itemWidth: 14, itemHeight: 10, icon: "roundRect" },
    tooltip: { ...tooltipStyle(t), trigger: "axis", axisPointer: { type: "shadow", shadowStyle: { color: t.surface2, opacity: 0.6 } } },
    xAxis: {
      type: "category",
      data: view.flips.map((f) => String(f.epoch)),
      name: tr("chart.epoch"),
      nameLocation: "middle",
      nameGap: 26,
      ...axisName(t),
      axisLabel: axisLabel(t),
      ...axisLine(t),
    },
    yAxis: { type: "value", name: tr("dyn.samples"), nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13, align: "left" }, minInterval: 1, axisLabel: axisLabel(t), axisLine: { show: false }, axisTick: { show: false }, ...gridLines(t) },
    series: [bar(tr("dyn.toWrong"), BAD(t), view.flips.map((f) => f.to_wrong)), bar(tr("dyn.toRight"), GOOD(t), view.flips.map((f) => f.to_right))],
  };
}

export function flipsRows(view: Pick<DynamicsView, "flips">): TableData {
  return { header: [tr("chart.epoch"), tr("dyn.toWrong"), tr("dyn.toRight")], rows: view.flips.map((f) => [String(f.epoch), String(f.to_wrong), String(f.to_right)]) };
}

// -- Grad-CAM strip -----------------------------------------------------------------------------

/** What the caption of one epoch of the strip says: the class the map explains. */
export function camCaption(ev: Pick<CamEvolution, "classes">, e: { epoch: number; cam_class?: number | null }): string {
  const name = e.cam_class == null ? null : (ev.classes[e.cam_class] ?? String(e.cam_class));
  return name == null ? tr("camev.noClass", { epoch: e.epoch }) : tr("camev.caption", { epoch: e.epoch, name });
}

/** The line under the strip: how many of the epochs with maps it shows. */
export function stripNote(shown: number, total: number): string {
  return shown < total ? tr("camev.some", { n: shown, total }) : tr("camev.all", { n: total });
}
