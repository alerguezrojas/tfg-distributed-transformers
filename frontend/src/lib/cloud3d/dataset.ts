import type { DatasetMap } from "../api";
import { decode } from "../net3d/data";
import { groupOf, legend, paint, type CloudFrame, type Images, type LegendRow } from "./data";

/** A dataset as a pretrained network sees it (docs/diseno_mapa.md): one frame, and each image with its neighbours in train. */
export interface SeenDataset extends Images<CloudFrame> {
  k: number;
  /** Split of each image, index in ``splits``. */
  split: number[];
  splits: string[];
  index: number[];
  near: Float32Array;
}

/** What the colours mean: its class, its split or how many of its neighbours are like it. */
export type MapColour = "class" | "split" | "near";
export const MAP_COLOURS: MapColour[] = ["class", "split", "near"];

export function readMap(m: DatasetMap): SeenDataset {
  const single = m.task !== "multilabel";
  const about = { n: m.split.length, groups: m.groups, labels: m.labels, single, binary: m.task === "binary", ordered: m.ordered };
  const pred = m.guess;
  const correct = m.labels.map((_, i) => single && groupOf(about, i) === pred[i]);
  const frame = { epoch: 0, pred, correct, xyz: decode(m.xyz).data, share: decode(m.share).data, score: m.score, kept: m.kept, mixed: [] };
  return { ...about, k: m.k, split: m.split, splits: m.splits.map((s) => s.split), index: m.index, near: decode(m.near).data, frames: [frame] };
}

export const nearOf = (d: SeenDataset, i: number): number[] => Array.from(d.near.subarray(i * d.k, (i + 1) * d.k));

/** All, some or none of its neighbours have something in common with an image. */
export const ALL = 2;
export const SOME = 1;
export const NONE = 0;
const nearKey = (share: number): number => (share > 0.999 ? ALL : share > 0.001 ? SOME : NONE);

const SPLITS = ["#6f7b8a", "#5aa9e6", "#ff9d5c"];                       // train is the ground: val and test stand out on it
const NEAR = { [ALL]: "#4d5a68", [SOME]: "#d9b44a", [NONE]: "#ff6b4a" } as const;

const keyOf = (d: SeenDataset, by: "split" | "near", i: number): number => (by === "split" ? d.split[i]! : nearKey(d.frames[0]!.share[i]!));
const colourOf = (by: "split" | "near", key: number): string => (by === "split" ? SPLITS[key % SPLITS.length]! : NEAR[key as keyof typeof NEAR]);

export function mapLegend(d: SeenDataset, by: MapColour): LegendRow[] {
  if (by === "class") return legend(d, d.frames[0]!, "true");
  const count = new Map<number, number>();
  for (let i = 0; i < d.n; i++) count.set(keyOf(d, by, i), (count.get(keyOf(d, by, i)) ?? 0) + 1);
  const keys = by === "split" ? d.splits.map((_, k) => k) : [NONE, SOME, ALL];
  return keys.map((key) => ({ key, colour: colourOf(by, key), count: count.get(key) ?? 0 }));
}

export function paintMap(d: SeenDataset, by: MapColour, only: number | null): { colours: Float32Array; lit: Uint8Array } {
  if (by === "class") return paint(d, d.frames[0]!, "true", only);
  const colours = new Float32Array(d.n * 3);
  const lit = new Uint8Array(d.n);
  for (let i = 0; i < d.n; i++) {
    const key = keyOf(d, by, i);
    const hex = colourOf(by, key);
    lit[i] = only === null || key === only ? 1 : 0;
    colours.set([1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255), i * 3);
  }
  return { colours, lit };
}
