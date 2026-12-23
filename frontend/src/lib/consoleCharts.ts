// What the live console draws from its state (lib/console.ts): the per-batch series, the GPU samples
// in the shape the Training tab's System charts take (so the same charts and tables serve both) and
// the tables behind each chart. Pure: no React.
import type { TableData } from "../components/ValueTable";
import { t as tr } from "../i18n";
import type { SystemGpu } from "./api";
import { RATE_WINDOW, type BatchPoint, type ConsoleState, type SystemPoint, type Thinned } from "./console";
import { NO_VALUE } from "./utils";

type Value = number | null;

export type BatchSeries = {
  x: number[];
  loss: Value[];
  running: Value[];
  lr: Value[];
  rate: Value[];
  step: Value[];
  wait: Value[];
  prep: Value[];
  fwd: Value[];
  bwd: Value[];
  opt: Value[];
  other: Value[];
};

export function batchSeries(batches: Thinned<BatchPoint>): BatchSeries {
  const p = batches.points;
  return {
    x: p.map((b) => b.x),
    loss: p.map((b) => b.loss),
    running: p.map((b) => b.running),
    lr: p.map((b) => b.lr),
    rate: p.map((b) => b.rate),
    step: p.map((b) => b.step),
    wait: p.map((b) => b.wait),
    prep: p.map((b) => b.prep),
    fwd: p.map((b) => b.fwd),
    bwd: p.map((b) => b.bwd),
    opt: p.map((b) => b.opt),
    other: p.map((b) => b.other),
  };
}

/** The parts of a step, in the order they are stacked: the wait for the DataLoader, then the five
 * phases that add up to the step (``prep`` to ``other``, see docs/eventos.md). */
export const STEP_PARTS = ["wait", "prep", "fwd", "bwd", "opt", "other"] as const;
export type StepPart = (typeof STEP_PARTS)[number];

/** Whether the run recorded the split (the five phases of at least one batch). */
export const hasPhases = (b: BatchSeries): boolean => [b.prep, b.fwd, b.bwd, b.opt, b.other].every((xs) => xs.some((v) => v != null));

/** One part of the step per batch, in milliseconds (null where it was not measured). */
export function stepPartsMs(b: BatchSeries): Record<StepPart, Value[]> {
  const ms = (xs: Value[]) => xs.map((v) => (v == null ? null : v * 1000));
  return { wait: ms(b.wait), prep: ms(b.prep), fwd: ms(b.fwd), bwd: ms(b.bwd), opt: ms(b.opt), other: ms(b.other) };
}

const medianOf = (xs: number[]): number => {
  const v = [...xs].sort((a, c) => a - c);
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m]! : (v[m - 1]! + v[m]!) / 2;
};

export type StepSplit = { n: number; parts: { part: StepPart; ms: number; pct: number }[] };

/** Where the step goes: the median of each part over the last ``window`` batches that carry the whole
 * split, in ms and as a share of the sum of those medians (so the shares add up to 100). ``null``
 * when no batch has it. */
export function stepSplit(b: BatchSeries, window: number = RATE_WINDOW): StepSplit | null {
  const ms = stepPartsMs(b);
  const rows: number[] = [];
  for (let i = 0; i < b.x.length; i++) {
    if (STEP_PARTS.every((k) => ms[k][i] != null)) rows.push(i);
  }
  const last = rows.slice(-window);
  if (!last.length) return null;
  const med = STEP_PARTS.map((k) => medianOf(last.map((i) => ms[k][i]!)));
  const total = med.reduce((a, c) => a + c, 0);
  return { n: last.length, parts: STEP_PARTS.map((part, j) => ({ part, ms: med[j]!, pct: total > 0 ? (100 * med[j]!) / total : 0 })) };
}
export const hasValues = (xs: Value[]): boolean => xs.some((v) => v != null);

/** The GPU samples as the System view's ``SystemGpu``: one per GPU index, ``t_s`` in seconds since
 * the run started (since the first sample if the start is unknown). A GPU missing from a sample
 * simply has no point there. */
export function gpuSeries(system: Thinned<SystemPoint>, startTime: number | null): SystemGpu[] {
  const points = system.points;
  if (!points.length) return [];
  const origin = startTime ?? points[0]!.t;
  const n = Math.max(...points.map((p) => p.gpus.length));
  return Array.from({ length: n }, (_, i) => {
    const mine = points.filter((p) => p.gpus[i] != null);
    const g = mine.map((p) => p.gpus[i]!);
    return {
      index: i,
      name: g[g.length - 1]?.name ?? "GPU",
      t_s: mine.map((p) => Math.max(0, p.t - origin)),
      util_pct: g.map((x) => x.util),
      mem_used_mb: g.map((x) => x.memUsedMb),
      power_w: g.map((x) => x.powerW),
      temp_c: g.map((x) => x.tempC),
      mem_total_mb: g.find((x) => x.memTotalMb != null)?.memTotalMb ?? null,
    };
  });
}

const fx = (digits: number) => (v: Value) => (v == null ? NO_VALUE : v.toFixed(digits));
const sci = (v: Value) => (v == null ? NO_VALUE : v.toExponential(3));

/** The table behind a per-batch chart: the fractional epoch, then the columns asked for. */
export function batchTable(b: BatchSeries, cols: { header: string; values: Value[]; fmt?: (v: Value) => string }[]): TableData {
  return {
    header: [tr("pace.epochFractional"), ...cols.map((c) => c.header)],
    rows: b.x.map((x, i) => [x.toFixed(3), ...cols.map((c) => (c.fmt ?? fx(4))(c.values[i] ?? null))]),
  };
}

export const lrFmt = sci;

/** Per-epoch losses when there are no batch events: the epoch, training and validation loss. */
export function epochLossTable(s: ConsoleState): TableData {
  return {
    header: [tr("chart.epoch"), tr("console.trainLoss"), tr("console.valLoss")],
    rows: s.epochPace.map((e) => [String(e.epoch), fx(4)(e.trainLoss), fx(4)(e.valLoss)]),
  };
}
