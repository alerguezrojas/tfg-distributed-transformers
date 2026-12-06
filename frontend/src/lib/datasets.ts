// Logic of the Dataset pages that needs no React: the links, which split is shown, the order of
// the classes and the options and table twin of the class chart. Like charts.ts it only builds
// data: the drawing is ECharts' (EChart.tsx) and the colours come from the theme tokens.
import type { EChartsCoreOption } from "echarts/core";
import type { DatasetDistribution, DatasetRow, DatasetSizes, SplitDistribution } from "./api";
import { axisLabel, esc, SANS, tooltipStyle, type ChartTheme } from "./charts";
import { compareSearch, EMPTY_STATE } from "./compare";
import { fmtInt } from "./format";
import { t as msg } from "../i18n";
import type { MessageKey } from "../i18n/en";
import type { TableData } from "../components/ValueTable";

export const SPLIT_KEYS = ["train", "val", "test"] as const;

export const datasetHref = (name: string) => `/datasets/${encodeURIComponent(name)}`;

/** The Runs table, already filtered to one dataset. */
export const runsOfDatasetHref = (name: string) => `/runs?dataset=${encodeURIComponent(name)}`;

/** The Compare page on one dataset. */
export const compareDatasetHref = (name: string) => `/compare${compareSearch({ ...EMPTY_STATE, dataset: name })}`;

/** The JPEG of the example of entry ``k`` of the distribution. */
export const exampleUrl = (name: string, k: number) => `/api/datasets/${encodeURIComponent(name)}/classes/${k}/image`;

/** The message that names the task of a dataset. */
export function taskKey(task: string, ordinal: boolean): MessageKey {
  if (task === "multilabel") return "ds.task.multilabel";
  if (task === "binary") return "ds.task.binary";
  return ordinal ? "ds.task.ordinal" : "ds.task.multiclass";
}

/** The split asked for (``?split=``) if the distribution has it, else the first one it has. */
export function pickSplit(d: DatasetDistribution, wanted: string | null): SplitDistribution | undefined {
  return d.splits.find((s) => s.split === wanted) ?? d.splits[0];
}

export function splitLabel(split: string): string {
  return split === "train" ? msg("ds.split.train") : split === "val" ? msg("ds.split.val") : split === "test" ? msg("ds.split.test") : split;
}

/** Sizes of the splits that exist, in the order train, validation, test. */
export function sizeItems(s: DatasetSizes): { split: string; n: number }[] {
  return SPLIT_KEYS.filter((k) => s[k] != null).map((k) => ({ split: k, n: s[k] as number }));
}

/** "19 classes" / "1 class". */
export function classCount(n: number): string {
  return n === 1 ? msg("ds.classes.one") : msg("ds.classes.n", { n });
}

/** "237,871 train, 122,342 val, 119,825 test" for a card of the index. */
export function sizeLine(s: DatasetSizes): string {
  return sizeItems(s)
    .map(({ split, n }) => `${fmtInt(n)} ${splitLabel(split).toLowerCase()}`)
    .join(", ");
}

/** Classes in the order they are shown: by size (largest first), except ordered classes (a grade),
 * whose order carries the meaning. Returns indexes into ``classes``/``counts``. */
export function classOrder(counts: number[], ordered: boolean): number[] {
  const idx = counts.map((_, i) => i);
  return ordered ? idx : idx.sort((a, b) => (counts[b] ?? 0) - (counts[a] ?? 0) || a - b);
}

/** Share of the split's samples that carry the class (None when the size of the split is unknown). */
export function share(count: number, n: number | null | undefined): number | null {
  return n ? count / n : null;
}

export function fmtShare(p: number): string {
  return `${fmtInt(p * 100, p < 0.1 ? 1 : 0)}${msg("ds.percent")}`;
}

/** Height of the chart: one row per class. */
export function chartHeight(n: number): number {
  return Math.max(200, 34 * n + 56);
}

export function distributionOption(d: DatasetDistribution, s: SplitDistribution, ordered: boolean, t: ChartTheme): EChartsCoreOption {
  const order = classOrder(s.counts, ordered);
  const names = order.map((i) => d.classes[i] ?? "");
  const values = order.map((i) => s.counts[i] ?? 0);
  return {
    animation: false,
    textStyle: { fontFamily: SANS, color: t.ink2 },
    grid: { left: 8, right: 64, top: 8, bottom: 8, containLabel: true },
    tooltip: {
      ...tooltipStyle(t),
      trigger: "item",
      formatter: (p: { dataIndex: number }) => {
        const c = values[p.dataIndex] ?? 0;
        const p0 = share(c, s.n);
        const head = `<b>${esc(names[p.dataIndex] ?? "")}</b>`;
        return [head, `${fmtInt(c)}${p0 == null ? "" : ` (${fmtShare(p0)})`}`].join("<br/>");
      },
    },
    xAxis: { type: "value", axisLabel: axisLabel(t), axisLine: { show: false }, axisTick: { show: false }, splitLine: { show: false }, show: false },
    yAxis: {
      type: "category",
      inverse: true,
      data: names,
      axisLabel: axisLabel(t, { width: 220, overflow: "truncate" }),
      axisLine: { lineStyle: { color: t.ruleStrong } },
      axisTick: { show: false },
    },
    series: [
      {
        type: "bar",
        data: values,
        barMaxWidth: 22,
        itemStyle: { color: t.accent, borderRadius: [0, 4, 4, 0] },
        label: { show: true, position: "right", color: t.ink, fontFamily: SANS, fontSize: 13, formatter: (p: { value: number }) => fmtInt(p.value) },
      },
    ],
  };
}

/** The values behind the chart, in the same order, with the share of the split when it is known. */
export function distributionRows(d: DatasetDistribution, s: SplitDistribution, ordered: boolean): TableData {
  const order = classOrder(s.counts, ordered);
  return {
    header: [msg("ds.col.class"), msg("ds.col.samples"), msg("ds.col.share")],
    rows: order.map((i) => {
      const c = s.counts[i] ?? 0;
      const p = share(c, s.n);
      return [d.classes[i] ?? "", String(c), p == null ? "-" : fmtShare(p)];
    }),
  };
}

/** The panel of the index as one line: what a dataset is, for the palette and the lists. */
export function rowSummary(r: Pick<DatasetRow, "n_classes" | "sizes">): string {
  return [classCount(r.n_classes), sizeLine(r.sizes)].filter(Boolean).join(", ");
}
