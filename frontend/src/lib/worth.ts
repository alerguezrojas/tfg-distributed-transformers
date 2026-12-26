import type { EChartsCoreOption } from "echarts/core";
import type { TableData } from "../components/ValueTable";
import { t as tr } from "../i18n";
import type { WorthMachine, WorthRun } from "./api";
import { axisLabel, axisName, esc, gridLines, SANS, tooltipStyle, type ChartTheme } from "./charts";
import { modelName } from "./names";
import { splitTitle } from "./runs";
import { fmtDuration, fmtMetric } from "./utils";

export const runName = (r: WorthRun): string => (r.model ? modelName(r.model) : tr("names.unknownModel"));

/** Times that mean something to a person: the axis is marked at these and not at powers of ten. */
const MARKS: [number, string][] = [
  [10, "10 s"], [30, "30 s"], [60, "1 min"], [300, "5 min"], [900, "15 min"], [3600, "1 h"], [4 * 3600, "4 h"], [12 * 3600, "12 h"], [24 * 3600, "24 h"], [72 * 3600, "72 h"], [240 * 3600, "240 h"],
];
const at = Math.log10;

/** The marks around some durations: one below the shortest, one above the longest and those between them. */
export function marksFor(seconds: number[]): [number, string][] {
  const from = MARKS.findLastIndex(([s]) => s <= Math.min(...seconds));
  const to = MARKS.findIndex(([s]) => s >= Math.max(...seconds));
  return MARKS.slice(Math.max(from, 0), to < 0 ? undefined : to + 1);
}

/** Flat until the next one that gets further, and then up. */
const stairs = (edge: WorthRun[]): [number, number][] =>
  edge.flatMap((r, i): [number, number][] => (i ? [[at(r.seconds), edge[i - 1]!.value], [at(r.seconds), r.value]] : [[at(r.seconds), r.value]]));

/** What each run reached against how long it took; the line goes up where paying more gets further. */
export function worthOption(m: WorthMachine, metric: string, t: ChartTheme): EChartsCoreOption {
  const quiet = { axisLine: { show: false }, axisTick: { show: false } };
  const seconds = m.runs.map((r) => r.seconds);
  const marks = marksFor(seconds);
  const label = new Map(marks.map(([s, text]) => [at(s).toFixed(4), text]));
  const point = (r: WorthRun) => ({
    value: [at(r.seconds), r.value], name: r.run_id,
    tip: `<b>${esc(runName(r))}</b><br/>${esc(splitTitle(r.title).details)}<br/>${esc(metric)} ${fmtMetric(r.value)} · ${fmtDuration(r.seconds)}`,
  });
  const edge = m.runs.filter((r) => r.edge);
  const dots = (runs: WorthRun[], color: string, size: number, z: number) => ({
    type: "scatter", symbolSize: size, z, itemStyle: { color, borderColor: t.surface, borderWidth: 0.5 }, emphasis: { scale: 1.4 }, data: runs.map(point),
  });
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 52, right: 24, top: 16, bottom: 48 },
    tooltip: { ...tooltipStyle(t), trigger: "item", formatter: (p: { data: { tip?: string } }) => p.data.tip ?? "" },
    xAxis: {
      type: "value", min: Math.min(at(marks[0]![0]), ...seconds.map(at)), max: Math.max(at(marks.at(-1)![0]), ...seconds.map(at)),
      name: tr("ds.worth.time"), nameLocation: "middle", nameGap: 30, ...axisName(t), ...quiet, splitLine: { show: false },
      axisLabel: axisLabel(t, { customValues: marks.map(([s]) => at(s)), formatter: (v: number) => label.get(v.toFixed(4)) ?? "" }),
    },
    yAxis: { type: "value", scale: true, axisLabel: axisLabel(t), ...quiet, ...gridLines(t) },
    series: [
      { type: "line", symbol: "none", silent: true, z: 1, lineStyle: { color: t.accent, width: 1.5, opacity: 0.6 }, data: stairs(edge) },
      dots(m.runs.filter((r) => !r.edge), t.train, 7, 2),
      dots(edge, t.accent, 10, 3),
    ],
  };
}

export function worthRows(m: WorthMachine, metric: string): TableData {
  return {
    header: [tr("runs.col.run"), tr("ds.worth.time"), metric, tr("ds.worth.edge")],
    rows: m.runs.map((r) => [`${runName(r)}, ${splitTitle(r.title).details}`, fmtDuration(r.seconds), fmtMetric(r.value), tr(r.edge ? "ds.worth.yes" : "ds.worth.no")]),
  };
}

/** The sentence over the chart: what the best one costs and whether nearly as much is had for less. */
export function worthReading(m: WorthMachine, near: number): string {
  const of = (id: string) => m.runs.find((r) => r.run_id === id)!;
  const best = of(m.best);
  const said = { best: runName(best), value: fmtMetric(best.value), time: fmtDuration(best.seconds), near: fmtMetric(near).replace(/0+$/, "") };
  if (!m.enough) return tr("ds.worth.only", said);
  const quick = of(m.enough);
  const times = best.seconds / quick.seconds;
  return tr("ds.worth.enough", { ...said, quick: runName(quick), quickTime: fmtDuration(quick.seconds), quickValue: fmtMetric(quick.value), times: times < 10 ? times.toFixed(1) : String(Math.round(times)) });
}
