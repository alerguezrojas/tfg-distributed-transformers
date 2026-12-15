// Logic of the replay of a training: the clock every figure follows, where each monitored sample
// sits in the matrix at each epoch, and the sentence of the epoch. Pure (no React, no DOM).
import { t } from "../i18n";
import type { EpochMap, ReplaySamples, RunDetail } from "./api";

// -- Clock -------------------------------------------------------------------------------------

/** A whole run takes about this long at normal speed, whatever its number of epochs. */
const RUN_MS = 24_000;
const MIN_EPOCH_MS = 350;
const MAX_EPOCH_MS = 1_800;

export const SPEEDS = [0.5, 1, 2] as const;
export type Speed = (typeof SPEEDS)[number];

/** Milliseconds between two epochs at normal speed. */
export function epochMs(n: number): number {
  return Math.min(MAX_EPOCH_MS, Math.max(MIN_EPOCH_MS, RUN_MS / Math.max(1, n - 1)));
}

/** Position in the run, as a fractional index over its epochs. Every figure draws from this one
 * clock, so they cannot drift apart. ``smooth = false`` (reduced motion) only stops at epochs. */
export class ReplayClock {
  private at = 0;
  private listeners = new Set<() => void>();
  playing = false;
  speed: Speed = 1;

  constructor(
    private count: number,
    readonly smooth = true,
  ) {}

  get size(): number {
    return this.count;
  }

  /** Position to draw: fractional between two epochs. */
  get pos(): number {
    return this.smooth ? this.at : this.index;
  }

  /** The last epoch reached: what every figure written in text talks about. */
  get index(): number {
    return Math.min(this.count - 1, Math.floor(this.at + 1e-9));
  }

  get atEnd(): boolean {
    return this.at >= this.count - 1;
  }

  /** A run in progress gains epochs while its page is open. */
  resize(count: number): void {
    if (count === this.count) return;
    this.count = count;
    this.at = Math.min(this.at, Math.max(0, count - 1));
    this.emit();
  }

  subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  private emit(): void {
    for (const fn of this.listeners) fn();
  }

  seek(index: number): void {
    this.at = Math.min(this.count - 1, Math.max(0, index));
    this.emit();
  }

  /** Play from where it is; from the first epoch when it is at the last. */
  play(): void {
    if (this.count < 2) return;
    if (this.atEnd) this.at = 0;
    this.playing = true;
    this.emit();
  }

  pause(): void {
    // Rest on a measured epoch, never between two.
    this.at = Math.round(this.at);
    this.playing = false;
    this.emit();
  }

  setSpeed(speed: Speed): void {
    this.speed = speed;
    this.emit();
  }

  tick(ms: number): void {
    if (!this.playing) return;
    this.at = Math.min(this.count - 1, this.at + (ms * this.speed) / epochMs(this.count));
    if (this.atEnd) this.playing = false;
    this.emit();
  }
}

// -- Epochs ------------------------------------------------------------------------------------

/** Index in ``stored`` of the last epoch up to ``epoch`` (data is not always stored at every
 * epoch), or -1 before the first one. */
export function storedIndex(stored: number[], epoch: number): number {
  let k = -1;
  for (let i = 0; i < stored.length && (stored[i] as number) <= epoch; i++) k = i;
  return k;
}

/** The stored epoch on show when it is not the current one (the monitor may skip epochs), or ``null``. */
export function olderEpoch(stored: number[], epoch: number | undefined): number | null {
  if (epoch === undefined) return null;
  const e = stored[storedIndex(stored, epoch)];
  return e === undefined || e === epoch ? null : e;
}

/** How far a sample has moved between two epochs at the fraction ``f`` of the way: it waits, so
 * that the epoch can be read, and then eases into its new place. */
export function travel(f: number): number {
  const u = Math.min(1, Math.max(0, (f - 0.35) / 0.65));
  return u * u * (3 - 2 * u);
}

// -- Samples -----------------------------------------------------------------------------------

/** For each epoch, the place of each sample inside its cell (true class, predicted class). A
 * sample that stays in its cell keeps its place as long as it fits in the first ``count`` ones;
 * the ones that arrive fill the gaps. So what moves on screen is what changed. */
export function slotsByEpoch(preds: number[][], labels: number[], nClasses: number): number[][] {
  const out: number[][] = [];
  preds.forEach((pred, e) => {
    const before = preds[e - 1];
    const cells = new Map<number, number[]>();
    pred.forEach((p, s) => {
      const cell = (labels[s] as number) * nClasses + p;
      const list = cells.get(cell);
      if (list) list.push(s);
      else cells.set(cell, [s]);
    });
    const slots = new Array<number>(pred.length).fill(0);
    for (const members of cells.values()) {
      const taken = new Set<number>();
      const waiting: number[] = [];
      for (const s of members) {
        const old = out[e - 1]?.[s];
        if (before && old !== undefined && before[s] === pred[s] && old < members.length) {
          slots[s] = old;
          taken.add(old);
        } else waiting.push(s);
      }
      let free = 0;
      for (const s of waiting) {
        while (taken.has(free)) free++;
        slots[s] = free++;
      }
    }
    out.push(slots);
  });
  return out;
}

/** The largest number of samples any cell holds at any epoch: it sets the size of the marks. */
export function fullestCell(preds: number[][], labels: number[], nClasses: number): number {
  let max = 0;
  for (const pred of preds) {
    const count = new Array<number>(nClasses * nClasses).fill(0);
    pred.forEach((p, s) => {
      const c = (labels[s] as number) * nClasses + p;
      max = Math.max(max, ++(count[c] as number));
    });
  }
  return max;
}

/** Largest pitch (px) at which ``n`` marks fit in a ``w`` x ``h`` cell, and the marks per row. */
export function packing(n: number, w: number, h: number, maxPitch = 9): { pitch: number; cols: number } {
  for (let pitch = maxPitch; pitch > 1; pitch -= 0.25) {
    const cols = Math.floor(w / pitch);
    if (cols * Math.floor(h / pitch) >= n) return { pitch, cols };
  }
  return { pitch: 1, cols: Math.max(1, Math.floor(w)) };
}

/** Confusion matrix of the monitored samples at one stored epoch: row = true class. */
export function countsAt(s: Pick<ReplaySamples, "preds" | "labels" | "classes">, k: number): number[][] {
  const m = s.classes.map(() => s.classes.map(() => 0));
  (s.preds[k] ?? []).forEach((p, i) => {
    const row = m[s.labels[i] as number];
    if (row) row[p] = (row[p] ?? 0) + 1;
  });
  return m;
}

export interface Turns {
  right: number;
  wrong: number;
  /** Samples answered well at this epoch. */
  correct: number;
  total: number;
}

/** Samples that came right and went wrong since the stored epoch before. */
export function turnsAt(s: Pick<ReplaySamples, "preds" | "labels">, k: number): Turns {
  const now = s.preds[k] ?? [];
  const before = s.preds[k - 1];
  const out: Turns = { right: 0, wrong: 0, correct: 0, total: now.length };
  now.forEach((p, i) => {
    const ok = p === s.labels[i];
    if (ok) out.correct++;
    if (!before) return;
    const was = before[i] === s.labels[i];
    if (ok && !was) out.right++;
    if (!ok && was) out.wrong++;
  });
  return out;
}

/** Times the answer for sample ``i`` changed during the run. */
export function changesOf(preds: number[][], i: number): number {
  let n = 0;
  for (let k = 1; k < preds.length; k++) if (preds[k]?.[i] !== preds[k - 1]?.[i]) n++;
  return n;
}

/** Positions of the samples, the ones whose answer changed the most first (ties by position). */
export function byChanges(preds: number[][], among?: number[]): number[] {
  const all = among ?? (preds[0] ?? []).map((_, i) => i);
  return all
    .map((i) => ({ i, n: changesOf(preds, i) }))
    .sort((a, b) => b.n - a.n || a.i - b.i)
    .map((x) => x.i);
}

// -- Sentence ----------------------------------------------------------------------------------

const f3 = (v: number) => v.toFixed(3);

/** What happened at epoch ``i`` of the run, in one or two sentences written from the data. */
export function epochSentence(d: Pick<RunDetail, "curves" | "metric_name">, i: number, samples: ReplaySamples | undefined): string {
  const c = d.curves[i];
  if (!c) return "";
  const parts: string[] = [];
  if (c.val_metric != null) {
    const before = d.curves.slice(0, i).map((x) => x.val_metric).filter((v): v is number => v != null);
    const p = { metric: d.metric_name, value: f3(c.val_metric) };
    if (before.length === 0) parts.push(t("replay.first", p));
    else {
      const best = Math.max(...before);
      const gain = c.val_metric - best;
      // Compared as they are read: a gain that three decimals do not show is a tie.
      if (f3(best) === p.value) parts.push(t("replay.tie", p));
      else if (gain > 0) parts.push(t("replay.best", { ...p, gain: f3(gain) }));
      else parts.push(t("replay.notBest", { ...p, best: f3(best) }));
    }
  }
  if (samples?.available) {
    const k = samples.epochs.indexOf(c.epoch);
    if (k >= 0) {
      const n = turnsAt(samples, k);
      parts.push(
        k === 0
          ? t("replay.correct", { n: n.correct, total: n.total })
          : t("replay.turns", { from: samples.epochs[k - 1], right: n.right, wrong: n.wrong, n: n.correct, total: n.total }),
      );
    }
  }
  return parts.join(" ");
}

/** '41 min' or '1 h 5 min' or '48 s': how long the run had been training. */
export function fmtTrained(seconds: number | null | undefined): string | null {
  if (seconds == null) return null;
  if (seconds < 90) return `${Math.round(seconds)} s`;
  const min = Math.round(seconds / 60);
  return min < 60 ? `${min} min` : `${Math.floor(min / 60)} h ${min % 60} min`;
}

// -- Curves ------------------------------------------------------------------------------------

/** Limits of a plot with a little air (never below zero for what cannot be negative), or ``null`` without two different values. */
export function limits(series: (number | null | undefined)[][]): [number, number] | null {
  const v = series.flat().filter((x): x is number => x != null && Number.isFinite(x));
  if (v.length === 0) return null;
  const lo = Math.min(...v);
  const hi = Math.max(...v);
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.08;
  return [lo >= 0 ? Math.max(0, lo - pad) : lo - pad, hi + pad];
}

/** 'M0,10 L100,20': the path of a series over a ``w`` x ``h`` plot; a missing value breaks it. */
export function linePath(values: (number | null | undefined)[], [lo, hi]: [number, number], w: number, h: number): string {
  const n = values.length;
  let pen = false;
  let d = "";
  values.forEach((v, i) => {
    if (v == null || !Number.isFinite(v)) {
      pen = false;
      return;
    }
    const x = n > 1 ? (i / (n - 1)) * w : 0;
    const y = h - ((v - lo) / (hi - lo)) * h;
    d += `${pen ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`;
    pen = true;
  });
  return d;
}

// -- Blocks ------------------------------------------------------------------------------------

export interface Profile {
  /** Names of the layers as they are written on the axis. */
  names: string[];
  /** Per stored epoch, one value per layer, ready to draw (log10 in a log map). */
  rows: (number | null)[][];
  /** The same values as they were measured. */
  raw: (number | null)[][];
  epochs: number[];
  log: boolean;
}

/** The layers of a map as a profile by depth: the blocks of a transformer when it has them
 * (counted from one, like the rest of the page), else every layer of the map. */
export function profileOf(map: EpochMap): Profile | null {
  const blocks = map.layers.map((l, i) => ({ l, i })).filter((x) => /^blocks\.\d+$/.test(x.l));
  const rows = blocks.length >= 2 ? blocks : map.layers.map((l, i) => ({ l, i }));
  if (rows.length < 2 || map.epochs.length === 0) return null;
  const raw = map.epochs.map((_, e) => rows.map(({ i }) => map.values[i]?.[e] ?? null));
  const draw = (v: number | null) => (v == null || (map.log && v <= 0) ? null : map.log ? Math.log10(v) : v);
  return {
    names: rows.map(({ l }) => (blocks.length >= 2 ? String(Number(l.slice(7)) + 1) : l)),
    rows: raw.map((r) => r.map(draw)),
    raw,
    epochs: map.epochs,
    log: map.log,
  };
}

/** Between two profiles, at the fraction ``u``; a layer missing in either keeps what there is. */
export function blend(a: (number | null)[], b: (number | null)[] | undefined, u: number): (number | null)[] {
  if (!b) return a;
  return a.map((v, i) => {
    const w = b[i] ?? null;
    return v == null ? w : w == null ? v : v + (w - v) * u;
  });
}
