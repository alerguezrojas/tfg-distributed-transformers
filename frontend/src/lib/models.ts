// Logic of the Models pages that needs no React: the columns of a network's silhouette, what its
// blocks see of the image, the log scales of the catalogue and the orders of the list.
import type { ModelRow, ModelStage } from "./api";

export const modelHref = (id: string) => `/models/${encodeURIComponent(id)}`;

/** The runs of a network in the Runs table. */
export const runsOfModelHref = (id: string) => `/runs?q=${encodeURIComponent(id)}`;

/** The Predictor with this network on the setup of its cost table. */
export const predictModelHref = (id: string, imgSize: number, batch: number) =>
  `/predictor?model=${encodeURIComponent(id)}&precision=amp&strategy=single&img_size=${imgSize}&batch=${batch}`;

/** One column of the silhouette: a block, or the stem or the final projection (``block`` null). */
export interface Column {
  stage: number;
  /** Number of the block in the whole network, from 1. */
  block: number | null;
  grid: number;
  channels: number;
}

/** The network as columns, input to output: one per block, so two silhouettes compare in depth. */
export function columns(stages: readonly ModelStage[]): Column[] {
  const out: Column[] = [];
  let n = 0;
  stages.forEach((s, stage) => {
    if (s.blocks === 0) out.push({ stage, block: null, grid: s.grid, channels: s.channels });
    for (let i = 0; i < s.blocks; i++) out.push({ stage, block: ++n, grid: s.grid, channels: s.channels });
  });
  return out;
}

export const depthOf = (stages: readonly ModelStage[]): number => stages.reduce((n, s) => n + s.blocks, 0);

/** Where a scale of doublings starts and ends: every silhouette shares these two. */
export interface Doublings {
  from: number;
  to: number;
}
export const GRID_SCALE: Doublings = { from: 4, to: 128 };
export const CHANNEL_SCALE: Doublings = { from: 8, to: 2048 };

/** Height (0 to 1) of a bar that grows the same each time its value doubles. */
export const doublings = (value: number, { from, to }: Doublings): number =>
  Math.min(1, Math.max(0, Math.log2(value / from) / Math.log2(to / from)));

/** Share of the image inside ``box`` ([x0, y0, x1, y1], end excluded), from 0 to 1. */
export function seenShare(box: readonly number[], size: number): number {
  const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = box;
  return ((x1 - x0) * (y1 - y0)) / (size * size);
}

/** Position of ``value`` on a logarithmic axis from ``lo`` to ``hi``, from 0 to 1. */
export const logPos = (value: number, lo: number, hi: number): number =>
  Math.min(1, Math.max(0, Math.log(value / lo) / Math.log(hi / lo)));

/** The axis of a set of values on a log scale: powers of ten that hold them all. */
export function logAxis(values: readonly number[]): { lo: number; hi: number; ticks: number[] } {
  const ok = values.filter((v) => v > 0);
  const lo = 10 ** Math.floor(Math.log10(Math.min(...ok)));
  const hi = 10 ** Math.ceil(Math.log10(Math.max(...ok)));
  const ticks: number[] = [];
  for (let v = lo; v <= hi * 1.001; v *= 10) ticks.push(Number(v.toPrecision(1)));
  return { lo, hi, ticks };
}

/** '85.8', '631', '0.38': three figures at most. */
export function fmtShort(v: number): string {
  if (v >= 100) return String(Math.round(v));
  return v >= 10 ? v.toFixed(1) : v.toFixed(2);
}

export type ModelOrder = "family" | "params" | "gflops";

/** The labels that fit under a log axis: all of them, or every other one when there are many. */
export const axisLabels = (ticks: readonly number[]): number[] => (ticks.length > 4 ? ticks.filter((_, i) => i % 2 === 0) : [...ticks]);

export function ordered(rows: readonly ModelRow[], order: ModelOrder): ModelRow[] {
  if (order === "family") return [...rows];
  const key = order === "params" ? "params_m" : "gflops";
  return [...rows].sort((a, b) => a[key] - b[key]);
}

/** The ends of the axis of a comparison: the values with a little air, never an empty range. */
export function valueAxis(values: readonly number[]): { lo: number; hi: number } {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const pad = (hi - lo) * 0.06 || Math.abs(hi) * 0.05 || 1;
  return { lo: lo - pad, hi: hi + pad };
}
