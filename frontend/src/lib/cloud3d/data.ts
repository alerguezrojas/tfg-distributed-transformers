import { t as tr } from "../../i18n";
import type { CloudView } from "../api";
import { rampAt, themeFor } from "../charts";
import { decode } from "../net3d/data";

export type CloudColour = "true" | "pred" | "outcome";

/** What every 3D view of the followed images knows of an epoch. The epoch 0 is the network before its first step. */
export interface Frame {
  epoch: number;
  pred: number[];
  correct: boolean[];
}

export interface CloudFrame extends Frame {
  xyz: Float32Array;
  /** Labels each image has in common with its neighbours, 0-1. */
  share: Float32Array;
  score: number;
  kept: number;
  mixed: { group: number; other: number; share: number; chance: number }[];
}

/** The followed images at every epoch. */
export interface Images<F extends Frame = Frame> {
  n: number;
  frames: F[];
  groups: string[];
  /** True classes of each image. */
  labels: number[][];
  /** One true class per image: what the colour and the neighbours go by. */
  single: boolean;
  /** One class that an image has or not. */
  binary: boolean;
  ordered: boolean;
}

export type Cloud = Images<CloudFrame>;

type Followed = Pick<CloudView, "pos" | "groups" | "labels" | "task" | "ordered">;

export const readImages = (v: Followed): Omit<Images, "frames"> => ({
  n: v.pos!.length, groups: v.groups!, labels: v.labels!, single: v.task !== "multilabel", binary: v.task === "binary", ordered: !!v.ordered,
});

export function readCloud(v: CloudView): Cloud {
  return {
    ...readImages(v),
    frames: v.epochs!.map((e) => ({ ...e, xyz: decode(e.xyz).data, share: decode(e.share).data })),
  };
}

/** The name of a group as it is read: a class, several, none or, when there is only one, not that one. */
export function groupName(c: Pick<Images, "groups" | "binary">, g: number): string {
  const classes = c.groups.length - 2;
  if (c.binary && g > classes) return tr("cloud.not", { name: c.groups[0]! });
  return g < classes ? c.groups[g]! : tr(g === classes ? "emb.multiple" : "emb.noLabel");
}

/** The true class of an image as an index in ``groups`` (the last one is "none", the one before "multiple"). */
export const groupOf = (c: Pick<Images, "labels" | "groups">, i: number): number => {
  const mine = c.labels[i]!;
  return mine.length === 1 ? mine[0]! : c.groups.length - (mine.length ? 2 : 1);
};

/** The canvas is dark in both themes. Fourteen classes have their own colour: the series of the charts and eight more. */
const DARK = themeFor(true);
const SERIES = [...DARK.series, "#f2d24b", "#7fdcc8", "#d2a8ff", "#e8e6e1", "#b0855a", "#8fa3bf", "#ff9ecb", "#5f8f3e"];
const RIGHT = "#5aa9e6";
const WRONG = "#ff7a59";

/** Light steps on a dark ground, from the lowest degree of a scale to the highest. */
const SCALE = ["#7d6cf0", "#3f97d6", "#2fb8a0", "#9ad35a", "#fde047"];

export function groupColour(c: Pick<Images, "groups" | "ordered">, g: number): string {
  const classes = c.groups.length - 2;
  if (g >= classes) return DARK.train;
  return c.ordered && classes > 2 ? rampAt(SCALE, g / (classes - 1)) : SERIES[g % SERIES.length]!;
}

export interface LegendRow {
  key: number;
  colour: string;
  count: number;
}

/** What the colours mean, with how many images there are of each. ``outcome``: 1 right, 0 wrong. */
export function legend(c: Images, frame: Frame, by: CloudColour): LegendRow[] {
  const count = new Map<number, number>();
  const add = (k: number) => count.set(k, (count.get(k) ?? 0) + 1);
  for (let i = 0; i < c.n; i++) keysOf(c, frame, by, i).forEach(add);
  if (by === "outcome") return [1, 0].map((key) => ({ key, colour: key ? RIGHT : WRONG, count: count.get(key) ?? 0 }));
  // A class the model predicts only at some epochs keeps its row in all of them: it may be the chosen one.
  if (by === "pred") c.frames.forEach((f) => f.pred.forEach((k) => count.has(k) || count.set(k, 0)));
  const keys = [...count.keys()];
  // With several labels per image the frequent ones come first; a class keeps its place otherwise.
  keys.sort((a, b) => (c.single ? a - b : count.get(b)! - count.get(a)!));
  return keys.map((key) => ({ key, colour: c.single ? groupColour(c, key) : DARK.accent, count: count.get(key)! }));
}

/** The row asked for in the address, if there is such a row. */
export function chosenRow(rows: LegendRow[], asked: string | null): number | null {
  return rows.find((r) => String(r.key) === asked)?.key ?? null;
}

const rgb = (hex: string): [number, number, number] => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16) / 255) as [number, number, number];

/** What an image is by a colour: its class, the one predicted, or 1 right and 0 wrong. Several when it has several labels. */
export function keysOf(c: Images, frame: Frame, by: CloudColour, i: number): number[] {
  if (by === "outcome") return [frame.correct[i] ? 1 : 0];
  if (by === "pred") return [frame.pred[i]!];
  return c.single ? [groupOf(c, i)] : c.labels[i]!;
}

/** RGB of every point and whether it stands out: the row chosen in the legend, or all of them. */
export function paint(c: Images, frame: Frame, by: CloudColour, only: number | null): { colours: Float32Array; lit: Uint8Array } {
  const colours = new Float32Array(c.n * 3);
  const lit = new Uint8Array(c.n);
  const made = new Map<string, [number, number, number]>();
  for (let i = 0; i < c.n; i++) {
    const has = keysOf(c, frame, by, i);
    lit[i] = only === null || has.includes(only) ? 1 : 0;
    const hex = by === "outcome" ? (has[0] ? RIGHT : WRONG) : c.single ? groupColour(c, has[0]!) : only === null ? DARK.train : DARK.accent;
    if (!made.has(hex)) made.set(hex, rgb(hex));
    colours.set(made.get(hex)!, i * 3);
  }
  return { colours, lit };
}

/** The images that live among those of other classes, the most constant first: the mean over all the epochs
 * breaks the ties of the one on screen. */
export function strangers(c: Cloud, now: number, top: number): number[] {
  if (!c.single) return [];
  const mean = (i: number) => c.frames.reduce((a, f) => a + f.share[i]!, 0) / c.frames.length;
  const here = c.frames[now]!.share;
  return Array.from({ length: c.n }, (_, i) => i)
    .filter((i) => here[i]! < 0.15)                        // 0 or 1 of ten: a float32 0.1 is over 0.1
    .map((i) => ({ i, m: mean(i) }))
    .sort((a, b) => a.m - b.m || a.i - b.i)
    .slice(0, top)
    .map((s) => s.i);
}

/** Half the width of the box in which nearly every point of every epoch fits. */
export function reach(frames: Pick<CloudFrame, "xyz">[]): number {
  const far = frames.flatMap((f) => Array.from({ length: f.xyz.length / 3 }, (_, i) => Math.max(...[0, 1, 2].map((k) => Math.abs(f.xyz[i * 3 + k]!)))));
  far.sort((a, b) => a - b);
  return far[Math.floor(0.995 * (far.length - 1))] || 1;
}

/** The points of any epoch between two boxes of half sides ``s`` and ``most``: with the corners of the small one, what
 * a view has to hold. The few beyond ``most`` are left out: one far image would shrink all the others. */
export function outside(frames: Float32Array[], s: number, most: number): [number, number, number][] {
  const out: [number, number, number][] = [];
  for (const f of frames)
    for (let i = 0; i < f.length; i += 3) {
      const p: [number, number, number] = [f[i]!, f[i + 1]!, f[i + 2]!];
      const far = Math.max(...p.map(Math.abs));
      if (far > s && far <= most) out.push(p);
    }
  return out;
}

/** The classes of a few images, the most common first. One with several labels counts in each, and one without any as such. */
export function around(c: Images, list: number[]): { name: string; count: number }[] {
  const count = new Map<number, number>();
  for (const i of list) for (const g of c.single || !c.labels[i]!.length ? [groupOf(c, i)] : c.labels[i]!) count.set(g, (count.get(g) ?? 0) + 1);
  return [...count].sort((a, b) => b[1] - a[1] || a[0] - b[0]).map(([g, n]) => ({ name: groupName(c, g), count: n }));
}
