// "Where it decides": in which block each answer is settled. The numbers come from the API
// (src/api/depth.py); only grouping and layout live here.
import type { EChartsCoreOption } from "echarts/core";
import type { TableData } from "../components/ValueTable";
import { t as tr } from "../i18n";
import type { DepthEpoch, DepthView } from "./api";
import { SANS, axisLabel, axisLine, axisName, gridLines, legendRows, legendStyle, tooltipStyle, type ChartTheme } from "./charts";

export const percent = (v: number): string => `${Math.round(100 * v)} %`;

/** How many images are settled at each block (not before). */
export function perBlock(e: Pick<DepthEpoch, "block">, blocks: number): number[] {
  const out = new Array<number>(blocks).fill(0);
  for (const b of e.block ?? []) if (b >= 1 && b <= blocks) out[b - 1]! += 1;
  return out;
}

/** The images settled at block ``at`` (from 1), the wrong ones first: they are the ones worth a look. */
export function imagesAt(e: Pick<DepthEpoch, "block" | "correct">, at: number): number[] {
  const list = (e.block ?? []).flatMap((b, i) => (b === at ? [i] : []));
  return list.sort((a, b) => Number(e.correct![a]) - Number(e.correct![b]) || a - b);
}

export interface ClassDepth {
  group: number;
  count: number;
  /** First block with half of its images settled. */
  half: number;
}

/** A class with fewer images says little about where it is settled. */
export const MIN_IMAGES = 5;

/** Where the images of each class are settled, the latest first. */
export function byClass(v: Pick<DepthView, "group" | "groups">, e: Pick<DepthEpoch, "block">): ClassDepth[] {
  const of = new Map<number, number[]>();
  (e.block ?? []).forEach((b, i) => {
    const g = v.group![i]!;
    of.set(g, [...(of.get(g) ?? []), b]);
  });
  return [...of]
    .filter(([, list]) => list.length >= MIN_IMAGES)
    .map(([group, list]) => ({ group, count: list.length, half: list.sort((a, b) => a - b)[Math.ceil(list.length / 2) - 1]! }))
    .sort((a, b) => b.half - a.half || b.count - a.count);
}

interface Row {
  name: string;
  values: number[];
  color: string;
  dashed?: boolean;
}

function lines(v: Pick<DepthView, "task" | "chance" | "blocks">, e: DepthEpoch, t?: ChartTheme): Row[] {
  const near = tr(v.task === "multilabel" ? "cloud.scoreMulti" : "cloud.score");
  const out: Row[] = [];
  if (e.settled) out.push({ name: tr("depth.settled"), values: e.settled, color: t?.accent ?? "" });
  if (e.right) out.push({ name: tr("depth.right"), values: e.right, color: t?.series[2] ?? "" });
  if (e.near) {
    out.push({ name: near, values: e.near, color: t?.series[1] ?? "" });
    if (v.chance != null) out.push({ name: tr("depth.chance"), values: v.blocks!.map(() => v.chance!), color: t?.train ?? "", dashed: true });
  }
  return out;
}

export function depthOption(v: Pick<DepthView, "task" | "chance" | "blocks">, e: DepthEpoch, t: ChartTheme): EChartsCoreOption {
  const rows = lines(v, e, t);
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 52, right: 24, top: 20 + 20 * legendRows(rows.map((r) => r.name)), bottom: 40 },
    legend: { ...legendStyle(t), itemWidth: 18, itemHeight: 3 },
    tooltip: { ...tooltipStyle(t), trigger: "axis", valueFormatter: (x: unknown) => percent(Number(x)) },
    xAxis: {
      type: "category", boundaryGap: false, data: v.blocks!.map((_, i) => String(i + 1)),
      name: tr("depth.block"), nameLocation: "middle", nameGap: 26, ...axisName(t), axisLabel: axisLabel(t), ...axisLine(t),
    },
    yAxis: {
      type: "value", min: 0, max: 1, axisLabel: { ...axisLabel(t), formatter: (x: number) => percent(x) },
      axisLine: { show: false }, axisTick: { show: false }, ...gridLines(t),
    },
    series: rows.map((r) => ({
      type: "line", name: r.name, data: r.values, symbol: "none", color: r.color, itemStyle: { color: r.color },
      lineStyle: { width: r.dashed ? 1.5 : 2, color: r.color, type: r.dashed ? [6, 4] : "solid" }, emphasis: { disabled: true },
    })),
  };
}

export function depthRows(v: Pick<DepthView, "task" | "chance" | "blocks">, e: DepthEpoch): TableData {
  const rows = lines(v, e);
  return {
    header: [tr("depth.block"), ...rows.map((r) => r.name)],
    rows: v.blocks!.map((_, i) => [String(i + 1), ...rows.map((r) => percent(r.values[i]!))]),
  };
}
