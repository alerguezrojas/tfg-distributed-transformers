// Pure logic of the "Inside the model" tour and workbench: the network read off the run's
// architecture table, one value per block and epoch from the layer study, and the plain readings
// each step of the tour shows. Nothing here draws; the components turn it into the figure.
import type { AlertRow, EpochMap } from "./api";
import { rampAt } from "./charts";

/** One stage of the network, as the architecture table of the run lists it. */
export interface Stage {
  key: string;
  name: string;
  operator: string;
  shape: string;
  params: string;
  /** Repeated blocks of the stage (0 when it is a single module). */
  blocks: number;
}

/** The stages of the architecture table (``ArchitectureView.table`` when ``has_spec``). The server
 * names the columns in the page's language, so they are read by position: stage, operator, output
 * shape, blocks, parameters. Without a spec the table is the generic list of modules: no stages. */
export function stagesOf(table: Record<string, string>[], hasSpec: boolean): Stage[] {
  if (!hasSpec || !table.length) return [];
  return table.map((row, i) => {
    const [name = "", operator = "", shape = "", blocks = "", params = ""] = Object.values(row);
    return {
      key: `${i}-${name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`,
      name, operator, shape, params,
      blocks: Number.parseInt(blocks, 10) || 0,
    };
  });
}

/** Blocks of all the stages together (the cells of the figure). */
export const totalBlocks = (stages: Stage[]): number => stages.reduce((n, s) => n + s.blocks, 0);

/** "Linear 768 → 6" reads "Linear 768 to 6": the arrow stays in the formal figure only. */
export function plainOperator(op: string, to: string): string {
  return op.replace(/\s*→\s*/g, ` ${to} `);
}

// A transformer block (ViT ``blocks.3``, Swin ``layers.1.blocks.0``) or a ResNet bottleneck
// (``layer2.1``): the units the figure draws one cell for.
const BLOCK = /(?:^|\.)blocks\.\d+$|^layer\d+\.\d+$/;

/** The rows of ``map`` that are blocks, in depth order, with their values per epoch. */
export interface BlockSeries {
  key: string;
  label: string;
  log: boolean;
  unit: boolean;
  epochs: number[];
  names: string[];
  rows: (number | null)[][];
}

export function blockSeries(map: EpochMap): BlockSeries | null {
  const idx = map.layers.map((name, i) => (BLOCK.test(name) ? i : -1)).filter((i) => i >= 0);
  if (!idx.length) return null;
  return {
    key: map.key,
    label: map.label,
    log: map.log,
    unit: map.unit_range,
    epochs: map.epochs,
    names: idx.map((i) => map.layers[i] ?? ""),
    rows: idx.map((i) => map.values[i] ?? []),
  };
}

/** The maps that have one row per block, in the order of the study. */
export function blockMaps(maps: EpochMap[]): BlockSeries[] {
  return maps.map(blockSeries).filter((s): s is BlockSeries => s !== null);
}

const positive = (v: number | null | undefined): v is number => v != null && Number.isFinite(v) && v > 0;
const finite = (v: number | null | undefined): v is number => v != null && Number.isFinite(v);

/** Range of the whole map (every block and epoch), so a colour means the same at every epoch. */
export function seriesRange(s: BlockSeries): { min: number; max: number } | null {
  if (s.unit) return { min: 0, max: 1 };
  const all = s.rows.flat().filter(s.log ? positive : finite).map((v) => (s.log ? Math.log10(v) : v));
  if (!all.length) return null;
  return { min: Math.min(...all), max: Math.max(...all) };
}

/** Colour of every block at epoch index ``e`` on ``ramp`` (``null``: no value there). */
export function blockColors(s: BlockSeries, e: number, ramp: string[]): (string | null)[] {
  const r = seriesRange(s);
  return s.rows.map((row) => {
    const v = row[e];
    if (!r || (s.log ? !positive(v) : !finite(v))) return null;
    const x = s.log ? Math.log10(v as number) : (v as number);
    return rampAt(ramp, r.max > r.min ? (x - r.min) / (r.max - r.min) : 0.5);
  });
}

/** Index of ``epoch`` in the study, else the last epoch. */
export function epochIndex(epochs: number[], epoch: number | null | undefined): number {
  const i = epoch == null ? -1 : epochs.indexOf(epoch);
  return i >= 0 ? i : Math.max(0, epochs.length - 1);
}

/** "Block 1" for ``blocks.0``: people count blocks from one, the layer names from zero. */
export const blockNumber = (i: number): number => i + 1;

/** The block that strayed furthest from its first epoch with data, up to epoch index ``upTo``:
 * its first value, its peak (the furthest point) and where it is at ``upTo``. ``factor`` is
 * peak / first for log metrics, ``null`` for the rest (then ``delta`` is peak - first). */
export interface Peak {
  block: number;
  first: number;
  firstEpoch: number;
  peak: number;
  peakEpoch: number;
  now: number;
  nowEpoch: number;
  factor: number | null;
  delta: number;
}

export function largestExcursion(s: BlockSeries, upTo: number): Peak | null {
  const ok = s.log ? positive : finite;
  let best: Peak | null = null;
  let score = -Infinity;
  s.rows.forEach((row, b) => {
    const firstAt = row.findIndex((v, i) => i <= upTo && ok(v));
    const now = row[upTo];
    if (firstAt < 0 || firstAt >= upTo || !ok(now)) return;
    const first = row[firstAt] as number;
    for (let i = firstAt + 1; i <= upTo; i++) {
      const v = row[i];
      if (!ok(v)) continue;
      const sc = s.log ? Math.abs(Math.log10(v / first)) : Math.abs(v - first);
      if (sc > score) {
        score = sc;
        best = {
          block: b, first, firstEpoch: s.epochs[firstAt] ?? 0, peak: v, peakEpoch: s.epochs[i] ?? 0,
          now: now as number, nowEpoch: s.epochs[upTo] ?? 0, factor: s.log ? v / first : null, delta: v - first,
        };
      }
    }
  });
  return best;
}

/** A ratio as people say it: "× 3.4" when it grew, "÷ 2.1" when it shrank, "≈ 1" when it held. */
export function ratioText(r: number, fmt: (v: number) => string): string {
  if (Math.abs(Math.log10(r)) < 0.01) return "≈ 1";
  return r >= 1 ? `× ${fmt(r)}` : `÷ ${fmt(1 / r)}`;
}

/** Lowest and highest value at epoch index ``e``, with their blocks. */
export function extremes(s: BlockSeries, e: number): { low: [number, number]; high: [number, number] } | null {
  let low: [number, number] | null = null;
  let high: [number, number] | null = null;
  s.rows.forEach((row, b) => {
    const v = row[e];
    if (!finite(v)) return;
    if (!low || v < low[1]) low = [b, v];
    if (!high || v > high[1]) high = [b, v];
  });
  return low && high ? { low, high } : null;
}

/** A block whose value spans more than ``ratio`` times over the run (positive values only):
 * the orange dot of the small multiples. */
export function variesALot(row: (number | null)[], ratio = 2): boolean {
  const v = row.filter(positive);
  if (v.length < 2) return false;
  return Math.max(...v) / Math.min(...v) > ratio;
}

/** Warnings and critical alerts per epoch (alerts without an epoch are left out). */
export interface EpochAlerts {
  epoch: number;
  warning: number;
  critical: number;
}

export function alertsByEpoch(alerts: AlertRow[], epochs: number[]): EpochAlerts[] {
  const by = new Map<number, EpochAlerts>(epochs.map((e) => [e, { epoch: e, warning: 0, critical: 0 }]));
  for (const a of alerts) {
    if (a.epoch == null) continue;
    const row = by.get(a.epoch) ?? { epoch: a.epoch, warning: 0, critical: 0 };
    if (a.level === "critical") row.critical += 1;
    else row.warning += 1;
    by.set(a.epoch, row);
  }
  return [...by.values()].sort((x, y) => x.epoch - y.epoch);
}

/** Alerts of one epoch, the critical ones first, one per code (the first message of each). */
export function epochAlertList(alerts: AlertRow[], epoch: number): { row: AlertRow; count: number }[] {
  const mine = alerts.filter((a) => a.epoch === epoch);
  const byCode = new Map<string, { row: AlertRow; count: number }>();
  for (const a of mine) {
    const got = byCode.get(a.code);
    if (got) got.count += 1;
    else byCode.set(a.code, { row: a, count: 1 });
  }
  return [...byCode.values()].sort((x, y) => Number(y.row.level === "critical") - Number(x.row.level === "critical"));
}

/** Heads of one block below ``limit`` entropy (attention that looks at very few tokens). */
export function narrowHeads(z: (number | null)[], limit = 0.3): number[] {
  return z.flatMap((v, h) => (finite(v) && v < limit ? [h] : []));
}

/** The last sample (index in ``samples``) taken in ``epoch``, else the last one before it. */
export function sampleOfEpoch(samples: { epoch: number }[], epoch: number): number | null {
  let pick: number | null = null;
  samples.forEach((s, i) => {
    if (s.epoch <= epoch) pick = i;
  });
  return pick;
}
