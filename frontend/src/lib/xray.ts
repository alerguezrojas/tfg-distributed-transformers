// Pure logic of the X-ray mode of "Inside the model" (docs/diseno_radiografia.md): colour scales,
// the grid of a map, the stored query nearest to a click, the order of the modules and the shapes
// of the miniature histograms. No React, no DOM: the components only draw what this computes.
import type { XrayModule, XrayStep } from "./api";
import { fmtValue, rampAt } from "./charts";

/** The maps of one block: ``[row][col]``. */
export type Grid = (number | null)[][];

export type XrayLayer = "token_norm" | "token_change" | "attn" | "rollout";
export const LAYERS: readonly XrayLayer[] = ["token_norm", "token_change", "attn", "rollout"];

export function isLayer(v: string | null): v is XrayLayer {
  return v !== null && (LAYERS as readonly string[]).includes(v);
}

/** The layers a radiograph can show: the two token maps always, the attention ones only with it. */
export function layersAvailable(hasAttention: boolean): XrayLayer[] {
  return hasAttention ? [...LAYERS] : ["token_norm", "token_change"];
}

/** ``v`` as an integer in ``[lo, hi]`` (``fallback`` when it is not a number). */
export function clampInt(v: string | number | null | undefined, lo: number, hi: number, fallback: number): number {
  const n = typeof v === "string" ? (v.trim() === "" ? NaN : Number(v)) : (v ?? NaN);
  return Number.isFinite(n) ? Math.min(Math.max(Math.trunc(n), lo), hi) : fallback;
}

/** Largest value of any number of nested arrays (0 when empty or not finite). */
export function maxOf(values: unknown): number {
  let m = 0;
  const walk = (x: unknown) => {
    if (Array.isArray(x)) x.forEach(walk);
    else if (typeof x === "number" && Number.isFinite(x) && x > m) m = x;
  };
  walk(values);
  return m;
}

/** The scale of a layer: 0 to the largest value over ALL its blocks (and heads), so that the same
 * colour means the same value when the depth slider moves. ``blocks`` is ``[block][row][col]``
 * (token maps) or ``[block][head][row][col]`` (attention). */
export function layerMax(blocks: unknown): number {
  return maxOf(blocks);
}

/** Position in ``[0, 1]`` of ``v`` on a linear scale ``min..max`` (``min`` is 0 unless said). */
export function unit(v: number, max: number, min = 0): number {
  return max > min ? Math.min(Math.max((v - min) / (max - min), 0), 1) : 0;
}

/** How a map is coloured: one scale for every block ("common") or the range of the map shown
 * ("own", its minimum to its maximum). Both are linear; the legend always says the range. */
export type ScaleMode = "common" | "own";
export const isScaleMode = (v: string | null): v is ScaleMode => v === "common" || v === "own";

/** The scale a layer starts with: attention and rollout look at where the weight concentrates, so
 * each map gets its own; the token maps show how a quantity grows with the depth, so they share one
 * unless it grows so much (``means``, one per block) that the first blocks would all look black. */
export function defaultScale(layer: XrayLayer, means: (number | null)[] = []): ScaleMode {
  if (layer === "attn" || layer === "rollout") return "own";
  const v = means.filter((m): m is number => m != null && m > 0);
  return v.length > 1 && Math.max(...v) > MAX_GROWTH * Math.min(...v) ? "own" : "common";
}
const MAX_GROWTH = 6;

/** Whether the reader can choose the scale of a layer: not the rollout (it does not change with the
 * depth, so it always has its own) nor the map of one patch (always its own). */
export const hasScaleChoice = (layer: XrayLayer, query: boolean): boolean => !query && layer !== "rollout";

/** Smallest and largest finite value of a map (``0..0`` when it has none). */
export function mapRange(map: Grid): { min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;
  for (const row of map) {
    for (const v of row) {
      if (v == null || !Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  return min > max ? { min: 0, max: 0 } : { min, max };
}

/** RGBA bytes (``h * w * 4``) of a map on the ramp ``stops``: mostly transparent where the value is
 * low (``floor`` of ``alpha``), so the picture shows through, and ``alpha`` at the scale's maximum
 * (the scale runs from ``min`` to ``max``).
 * ``alpha = 1, floor = 1`` gives an opaque map (the small multiples). */
export function heatPixels(map: Grid, max: number, stops: string[], alpha = 0.78, floor = 0.2, min = 0): Uint8ClampedArray<ArrayBuffer> {
  const h = map.length;
  const w = map[0]?.length ?? 0;
  const out = new Uint8ClampedArray(new ArrayBuffer(h * w * 4));
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const v = map[r]![c];
      if (v == null) continue;                // not comparable: left transparent
      const u = unit(v, max, min);
      const hex = rampAt(stops, u);
      const o = (r * w + c) * 4;
      out[o] = parseInt(hex.slice(1, 3), 16);
      out[o + 1] = parseInt(hex.slice(3, 5), 16);
      out[o + 2] = parseInt(hex.slice(5, 7), 16);
      out[o + 3] = Math.round(255 * alpha * (floor + (1 - floor) * u));
    }
  }
  return out;
}

/** Whether a map has no comparable value at all (every cell null). */
export const isNotComparable = (map: Grid): boolean => map.length > 0 && map.every((row) => row.every((v) => v == null));

/** Row and column of the largest value of a map, with the value (``null`` for an empty map). */
export function peakOf(map: Grid): { row: number; col: number; value: number } | null {
  let best: { row: number; col: number; value: number } | null = null;
  map.forEach((line, row) =>
    line.forEach((value, col) => {
      if (value != null && (!best || value > best.value)) best = { row, col, value };
    }),
  );
  return best;
}

/** The cell of a map under a click at fractions ``(fx, fy)`` of the picture's width and height. */
export function cellAt(fx: number, fy: number, h: number, w: number): { row: number; col: number } {
  return {
    row: clampInt(Math.floor(fy * h), 0, h - 1, 0),
    col: clampInt(Math.floor(fx * w), 0, w - 1, 0),
  };
}

/** Row and column of a flat index in a grid of width ``w``. */
export const cellOf = (index: number, w: number) => ({ row: Math.floor(index / w), col: index % w });

/** The stored query (position in ``queryIndex``) nearest to the cell ``(row, col)``, or ``null``
 * when none is stored. Ties go to the first. */
export function nearestQuery(queryIndex: number[], w: number, row: number, col: number): number | null {
  let best: number | null = null;
  let bestD = Infinity;
  queryIndex.forEach((idx, q) => {
    const c = cellOf(idx, w);
    const d = (c.row - row) ** 2 + (c.col - col) ** 2;
    if (d < bestD) {
      bestD = d;
      best = q;
    }
  });
  return best;
}

/** Where to draw a cell of an ``h x w`` grid over the picture, as percentages of its side. */
export function cellBox(row: number, col: number, h: number, w: number) {
  return { left: (100 * col) / w, top: (100 * row) / h, width: 100 / w, height: 100 / h };
}

/** The block that follows ``block`` while playing, or ``null`` at the last one (it does not loop). */
export const nextBlock = (block: number, total: number): number | null => (block + 1 < total ? block + 1 : null);

/** Gradient of a ramp as a CSS ``linear-gradient`` (for the legend). */
export function rampGradient(stops: string[]): string {
  return `linear-gradient(to right, ${stops.join(", ")})`;
}

/** A value in two significant digits as a plain decimal, never in scientific notation
 * (``0.000010``, ``0.0021``, ``0.079``, ``0.4``, ``160``). */
export function fmtPlain(v: number): string {
  if (v === 0 || !Number.isFinite(v)) return "0";
  const exp = Math.floor(Math.log10(Math.abs(v)));
  const two = Number(v.toPrecision(2));
  return exp >= -1 ? String(two) : two.toFixed(1 - exp);
}

/** Legend ends of a scale: its minimum (0 unless said) and its maximum in two significant digits, as
 * plain decimals. A minimum under 1e-4 that is at least 1000 times smaller than the maximum is
 * written as 0: at that scale it cannot be told apart. */
export function scaleEnds(max: number, min = 0): [string, string] {
  const lo = min < 1e-4 && max >= 1000 * min ? 0 : min;
  return [fmtPlain(lo), fmtPlain(max)];
}

// -- Step: modules ---------------------------------------------------------------------------

export type ModuleOrder = "depth" | "time";

export interface ModuleGroup {
  /** Index in ``blocks``; -1 for the modules outside the blocks. */
  block: number;
  modules: { index: number; module: XrayModule }[];
  fwdMs: number;
}

/** The modules grouped by block in the order of execution (the groups in order of first
 * appearance, so the stem comes first and the head last). */
export function groupByBlock(modules: XrayModule[]): ModuleGroup[] {
  const groups: ModuleGroup[] = [];
  const byBlock = new Map<number, ModuleGroup>();
  modules.forEach((module, index) => {
    let g = byBlock.get(module.block);
    if (!g) {
      g = { block: module.block, modules: [], fwdMs: 0 };
      byBlock.set(module.block, g);
      groups.push(g);
    }
    g.modules.push({ index, module });
    g.fwdMs += module.fwd_ms ?? 0;
  });
  return groups;
}

/** Module indices by time (slowest first; ties and missing times keep the depth order). */
export function byTime(modules: XrayModule[]): number[] {
  return modules
    .map((m, i) => ({ i, ms: m.fwd_ms ?? -1 }))
    .sort((a, b) => b.ms - a.ms || a.i - b.i)
    .map((x) => x.i);
}

/** Largest forward time of the modules (the bar of a row is a share of it). */
export const maxForward = (modules: XrayModule[]): number => Math.max(0, ...modules.map((m) => m.fwd_ms ?? 0));

/** Share of ``part`` in ``total`` as a width in percent, at least ``min`` when ``part`` is positive
 * (a thin bar stays visible). */
export function barWidth(part: number | null | undefined, total: number, min = 2): number {
  if (!part || part <= 0 || total <= 0) return 0;
  return Math.min(100, Math.max(min, (100 * part) / total));
}

/** Share of the step that no module accounts for, in percent (``null`` without data). */
export function outsideShare(step: Pick<XrayStep, "step_ms" | "outside_ms">): number | null {
  return step.step_ms && step.outside_ms != null && step.step_ms > 0 ? (100 * step.outside_ms) / step.step_ms : null;
}

// -- Miniature histograms ---------------------------------------------------------------------

/** Heights (0-1) of the bars of a histogram, relative to its tallest bin. */
export function histBars(counts: number[]): number[] {
  const top = Math.max(0, ...counts);
  return counts.map((c) => (top > 0 ? c / top : 0));
}

/** SVG path of the outline of a histogram in a ``w x h`` box (area under the bars). */
export function histPath(counts: number[], w: number, h: number): string {
  const bars = histBars(counts);
  if (!bars.length) return "";
  const step = w / bars.length;
  const f = (n: number) => Number(n.toFixed(2));
  const pts = bars.flatMap((b, i) => [`${f(i * step)} ${f(h - b * h)}`, `${f((i + 1) * step)} ${f(h - b * h)}`]);
  return `M0 ${h} L${pts.join(" L")} L${f(w)} ${h} Z`;
}

/** Edges of the bins of a histogram between ``min`` and ``max`` (``bins + 1`` values). */
export function binEdges(min: number, max: number, bins: number): number[] {
  return Array.from({ length: bins + 1 }, (_, i) => min + ((max - min) * i) / Math.max(bins, 1));
}

// -- Text ------------------------------------------------------------------------------------

/** A time in milliseconds: three significant digits, ``-`` when missing. */
export function fmtMs(ms: number | null | undefined): string {
  if (ms == null) return "-";
  if (ms >= 100) return `${Math.round(ms)} ms`;
  return `${Number(ms.toPrecision(3))} ms`;
}

/** A statistic (RMS, mean...) in two significant digits, ``-`` when missing. */
export const fmtStat = (v: number | null | undefined): string => (v == null ? "-" : fmtValue(v, 3));

/** A fraction as a percentage (``12%``), ``-`` when missing. */
export const fmtShare = (v: number | null | undefined): string => (v == null ? "-" : `${Math.round(v * 100)}%`);

/** A share of the attention as a percentage: whole numbers from 1 %, one decimal below, and
 * ``<0.1%`` for what is not zero but would round to it (the decimal point is the same in both languages). */
export function fmtSmallShare(v: number | null | undefined): string {
  if (v == null) return "-";
  const pct = v * 100;
  if (pct >= 1) return `${Math.round(pct)}%`;
  if (pct <= 0) return "0%";
  return pct < 0.1 ? "<0.1%" : `${pct.toFixed(1)}%`;
}

/** Whether a share is above zero but under 0.1 %, which has its own sentence instead of a number. */
export const isTinyShare = (v: number | null | undefined): boolean => v != null && v > 0 && v < 0.001;

/** Last segment of a module's dotted name (``blocks.3.attn.qkv`` -> ``attn.qkv`` inside a block). */
export function shortName(name: string, block: number): string {
  if (block < 0) return name;
  const m = /(?:^|\.)(?:blocks|layers\.\d+\.blocks|layer\d+)\.\d+\.(.+)$/.exec(name);
  return m?.[1] ?? name;
}

/** The pick of an epoch for a view: the wanted one if it exists, else the best epoch if it has
 * data, else the last. ``null`` without epochs. */
export function pickEpoch(epochs: number[], wanted: number | null, best: number | null): number | null {
  if (!epochs.length) return null;
  if (wanted != null && epochs.includes(wanted)) return wanted;
  if (best != null && epochs.includes(best)) return best;
  return epochs[epochs.length - 1] ?? null;
}

// -- Filmstrip ---------------------------------------------------------------------------------

/** Mean of the finite cells of a map (``null`` when it has none). */
export function meanOf(map: Grid): number | null {
  const v = map.flat().filter((x): x is number => x != null && Number.isFinite(x));
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}

/** The figure under each frame: the mean of the map for the token maps; for the attention, whose
 * mean hardly moves (the weights add up to one), the weight of the patch it looks at the most. */
export const frameStat = (layer: XrayLayer, map: Grid): number | null => (layer === "attn" ? (peakOf(map)?.value ?? null) : meanOf(map));

// -- Step: the bar to scale and the matrix of modules --------------------------------------------

export type StepPartKind = "fwdOut" | "fwd" | "bwd" | "rest" | "restAll" | "overhead";
export interface StepPart {
  kind: StepPartKind;
  /** Block (from zero) for ``fwd`` and ``bwd``. */
  block: number | null;
  ms: number;
}

/** The step cut into what was measured, in the order it runs: forward outside the blocks, forward
 * of each block, backward of each block (last block first), the rest and the cost of measuring.
 * Every width is a duration; the order inside "outside the blocks" and the rest is not recorded. */
export function stepParts(step: Pick<XrayStep, "blocks" | "modules" | "outside_ms" | "overhead_ms">): StepPart[] {
  const out: StepPart[] = [];
  const add = (kind: StepPartKind, block: number | null, ms: number | null | undefined) => {
    if (ms != null && ms > 0) out.push({ kind, block, ms });
  };
  add("fwdOut", null, step.modules.filter((m) => m.block < 0).reduce((s, m) => s + (m.fwd_ms ?? 0), 0));
  step.blocks.forEach((b, i) => add("fwd", i, b.fwd_ms));
  for (let i = step.blocks.length - 1; i >= 0; i--) add("bwd", i, step.blocks[i]!.bwd_ms);
  // Older captures did not time the measuring itself: it is inside the rest, and the name says so.
  add(step.overhead_ms == null ? "restAll" : "rest", null, step.outside_ms);
  add("overhead", null, step.overhead_ms);
  return out;
}

/** Total of each kind of part, in order of appearance. */
export function partTotals(parts: StepPart[]): { kind: StepPartKind; ms: number }[] {
  const by = new Map<StepPartKind, number>();
  for (const p of parts) by.set(p.kind, (by.get(p.kind) ?? 0) + p.ms);
  return [...by].map(([kind, ms]) => ({ kind, ms }));
}

export const MODULE_METRICS = ["time", "act", "grad", "wgrad", "off"] as const;
export type ModuleMetric = (typeof MODULE_METRICS)[number];

export function moduleValue(m: XrayModule, metric: ModuleMetric): number | null {
  const v = { time: m.fwd_ms, act: m.act.rms, grad: m.grad_rms, wgrad: m.wgrad_rms, off: m.units_off }[metric];
  return v != null && Number.isFinite(v) ? v : null;
}

export interface MatrixRow {
  name: string;
  kind: string;
  /** Index in ``modules`` of this row's module in each block, ``null`` where the block has none. */
  cells: (number | null)[];
}

/** Modules x blocks: one row per module name inside a block, in order of execution. Blocks that are
 * not all alike (Swin, ResNet) leave the cells of the modules they lack empty. */
export function moduleMatrix(modules: XrayModule[], nBlocks: number): MatrixRow[] {
  const rows = new Map<string, MatrixRow>();
  modules.forEach((m, i) => {
    if (m.block < 0 || m.block >= nBlocks) return;
    const name = shortName(m.name, m.block);
    let row = rows.get(name);
    if (!row) {
      row = { name, kind: m.kind, cells: Array<number | null>(nBlocks).fill(null) };
      rows.set(name, row);
    }
    row.cells[m.block] = i;
  });
  return [...rows.values()];
}

export interface MatrixScale {
  min: number;
  max: number;
  log: boolean;
  /** The scale stops below the largest values, which all take the deepest shade. */
  capped?: boolean;
}

/** Scale of the matrix: from zero, or in decades when the largest value is over 100 times the
 * smallest positive one (a linear scale would leave all but a few cells blank). Times and shares
 * are always linear (``decades = false``): there, what is near zero is meant to look like nothing. */
export function matrixScale(values: (number | null)[], decades = true): MatrixScale {
  const pos = values.filter((v): v is number => v != null && v > 0);
  if (!pos.length) return { min: 0, max: 0, log: false };
  const max = Math.max(...pos);
  const min = Math.min(...pos);
  if (decades && max > 100 * min) return { min, max, log: true };
  // One slow module (a first call, a stall) would leave all the others in the palest shade.
  const usual = [...pos].sort((a, b) => a - b)[Math.floor(0.95 * (pos.length - 1))]!;
  return max > 2 * usual ? { min: 0, max: usual, log: false, capped: true } : { min: 0, max, log: false };
}

export function matrixUnit(v: number | null, s: MatrixScale): number {
  if (v == null || v <= 0) return 0;
  return s.log ? unit(Math.log10(v), Math.log10(s.max), Math.log10(s.min)) : unit(v, s.max, s.min);
}
