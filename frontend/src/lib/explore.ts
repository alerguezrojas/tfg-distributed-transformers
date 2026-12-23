// Logic of the Explore views (Datasets and Models) without React: sizes, links to Launch and the
// map of accuracy against size.
import type { EChartsCoreOption } from "echarts/core";
import type { TableData } from "../components/ValueTable";
import { t as msg } from "../i18n";
import type { DownloadState, ExploreModel, ExploreModels, ModelPoint } from "./api";
import { axisLabel, axisLine, axisName, esc, gridLines, SANS, tooltipStyle, type ChartTheme } from "./charts";
import { fmtInt } from "./format";
import { modelName } from "./names";

/** "35 MB", "1.2 GB": what a download weighs. */
export function fmtBytes(bytes: number): string {
  if (bytes >= 1e9) return `${fmtInt(bytes / 1e9, 1)} GB`;
  if (bytes > 0 && bytes < 1e5) return `${fmtInt(Math.max(bytes / 1e3, 1))} kB`;
  return `${fmtInt(bytes / 1e6, bytes < 1e7 ? 1 : 0)} MB`;
}

/** Launch with the form on this dataset's config. */
export const trainDatasetHref = (config: string) => `/launch?config=${encodeURIComponent(config)}`;

/** Launch with the form on this network; ``resize`` when it was prepared for another image size. */
export const trainModelHref = (m: Pick<ExploreModel, "name" | "resize_to">) =>
  `/launch?model=${encodeURIComponent(m.name)}${m.resize_to ? "&resize=1" : ""}`;

export const pictureUrl = (name: string, k: number) => `/explore/${name}_${k}.png`;

const LICENSES: Record<string, string> = { "apache-2.0": "Apache 2.0", mit: "MIT", "cc-by-nc-4.0": "CC BY-NC 4.0", "cc-by-4.0": "CC BY 4.0", "bsd-3-clause": "BSD 3-Clause" };

/** The license as it is written; one we do not know keeps its identifier. */
export const licenseName = (id: string) => LICENSES[id] ?? id;

/** How far a download has got, from 0 to 1. */
export const progressOf = (d: DownloadState) => (d.total > 0 ? Math.min(d.done / d.total, 1) : 0);

/** How often to ask again: only while something is on its way. */
export function pollMs(downloads: DownloadState[]): number | false {
  return downloads.some((d) => d.state === "running") ? 1500 : false;
}

const recommended = (e: ExploreModels) => new Set(e.shelves.flatMap((s) => s.models.map((m) => m.name)));

/** Where the map starts: under it there are only a few very small networks, which would squash the rest. */
const FLOOR = 70;

/** How many networks the map leaves out (they are in its table). */
export const below = (e: ExploreModels) => e.points.filter((p) => p.top1 < FLOOR).length;

/** Every checked network by its size (log) and its accuracy; the recommended ones in the accent and
 * the ViT-B/16 of the project named on the drawing. */
export function mapOption(e: ExploreModels, t: ChartTheme): EChartsCoreOption {
  const chosen = recommended(e);
  const at = (p: ModelPoint) => ({ value: [p.params_m, p.top1], name: p.name });
  const rest = e.points.filter((p) => p.top1 >= FLOOR && !chosen.has(p.name) && p.name !== e.reference.name);
  const least = Math.min(...e.points.filter((p) => p.top1 >= FLOOR).map((p) => p.params_m), 10);
  const dot = (name: string, data: ReturnType<typeof at>[], size: number, itemStyle: object, extra: object = {}) => ({ type: "scatter", name, data, symbolSize: size, cursor: "pointer", itemStyle, ...extra });
  return {
    animation: false,
    textStyle: { fontFamily: SANS },
    grid: { left: 44, right: 64, top: 40, bottom: 44 },
    legend: { left: 0, top: 0, itemGap: 18, itemWidth: 9, itemHeight: 9, textStyle: { color: t.ink2, fontFamily: SANS, fontSize: 12 } },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "item",
      formatter: (p: { data?: { value: [number, number]; name: string } }) =>
        p.data ? `<b>${esc(p.data.name)}</b><br/>${msg("ex.map.tip", { top1: fmtInt(p.data.value[1], 1), params: fmtInt(p.data.value[0], 1) })}` : "",
    },
    xAxis: { type: "log", min: Math.floor(least), max: 100, name: msg("ex.map.params"), nameLocation: "middle", nameGap: 28, ...axisName(t), ...axisLine(t), axisLabel: axisLabel(t), splitLine: { show: false } },
    yAxis: { type: "value", min: FLOOR, max: 90, interval: 5, axisLabel: axisLabel(t), axisLine: { show: false }, axisTick: { show: false }, ...gridLines(t) },
    series: [
      dot(msg("ex.map.rest"), rest.map(at), 7, { color: t.ink3, opacity: 0.45 }),
      dot(msg("ex.map.chosen"), e.points.filter((p) => chosen.has(p.name)).map(at), 11, { color: t.accent, borderColor: t.surface, borderWidth: 1.5 }),
      dot(modelName(e.reference.name), [at(e.reference)], 13, { color: t.series[1] ?? t.valLoss, borderColor: t.surface, borderWidth: 1.5 }, {
        symbol: "diamond",
        label: { show: true, formatter: modelName(e.reference.name), position: "right", color: t.ink, fontFamily: SANS, fontSize: 12 },
      }),
    ],
  };
}

export function mapTable(e: ExploreModels): TableData {
  return {
    header: [msg("ex.map.name"), msg("ex.map.params"), msg("ex.map.top1")],
    rows: [...e.points].sort((a, b) => b.top1 - a.top1).map((p) => [p.name, p.params_m.toFixed(1), p.top1.toFixed(1)]),
  };
}
