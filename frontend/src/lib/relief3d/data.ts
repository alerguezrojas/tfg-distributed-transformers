import type { ReliefView } from "../api";
import { readImages, type Frame, type Images } from "../cloud3d/data";
import { decode } from "../net3d/data";

export interface ReliefFrame extends Frame {
  /** What the right answer of each image lacks to be sure, 0-1. */
  height: Float32Array;
  /** Mean height of its neighbours. */
  around: Float32Array;
  alone: number[];
  together: number[];
  high: number;
}

export interface Relief extends Images<ReliefFrame> {
  /** Place of each image on the map, two values each, the same at every epoch. */
  floor: Float32Array;
}

/** What the scene needs: the places of the images and their heights at each epoch. */
export interface Heights {
  n: number;
  floor: Float32Array;
  frames: { height: Float32Array }[];
}

export function readRelief(v: ReliefView): Relief {
  return {
    ...readImages(v),
    floor: decode(v.floor!).data,
    frames: v.epochs!.map((e) => ({ ...e, height: decode(e.height).data, around: decode(e.around).data })),
  };
}

export interface Ground {
  /** Points on each side of the square grid. */
  side: number;
  /** ``[cell * n + image]``: what each image counts in the height of a cell. */
  weight: Float32Array;
  /** Whether there are images around, 0-1: there is no ground where nothing was seen. */
  solid: Float32Array;
}

/** Weight of the level ground under everything: a single image cannot raise a hill, it takes several together. */
const LEVEL = 1;

/** The ground between the images: at every cell, the mean of the ones around it (a Gaussian of width ``reach``) and of
 * the level ground. It only depends on the map, so it is worked out once for all the epochs. ``at``: places from -1 to 1. */
export function groundOf(at: Float32Array, side: number, reach: number): Ground {
  const n = at.length / 2;
  const weight = new Float32Array(side * side * n);
  const solid = new Float32Array(side * side);
  for (let c = 0; c < side * side; c++) {
    const x = (2 * (c % side)) / (side - 1) - 1;
    const y = (2 * Math.floor(c / side)) / (side - 1) - 1;
    let total = 0;
    for (let i = 0; i < n; i++) total += weight[c * n + i] = Math.exp(-((at[2 * i]! - x) ** 2 + (at[2 * i + 1]! - y) ** 2) / (2 * reach * reach));
    solid[c] = Math.min(1, total);
    for (let i = 0; i < n; i++) weight[c * n + i]! /= total + LEVEL;
  }
  return { side, weight, solid };
}

/** The height of every cell for the heights of the images. */
export function raise(g: Ground, height: ArrayLike<number>, out: Float32Array): Float32Array {
  const n = height.length;
  for (let c = 0; c < g.solid.length; c++) {
    let h = 0;
    for (let i = 0; i < n; i++) h += g.weight[c * n + i]! * height[i]!;
    out[c] = h;
  }
  return out;
}

/** Places from -1 to 1 with nearly all the images inside; the few beyond stay on the edge. */
export function spread(floor: Float32Array): Float32Array {
  const far = Array.from(floor, Math.abs).sort((a, b) => a - b);
  const most = far[Math.floor(0.99 * (far.length - 1))] || 1;
  return floor.map((v) => Math.max(-1, Math.min(1, v / most)));
}

export interface Mistake {
  group: number;
  answer: number;
  count: number;
}

/** What is taken for what in the high zones, the most common first. Only with one class per image. */
export function mistakes(c: Pick<Relief, "single">, frame: ReliefFrame, groupOf: (i: number) => number, top = 3): Mistake[] {
  if (!c.single) return [];
  const count = new Map<string, Mistake>();
  for (const i of frame.together) {
    const [group, answer] = [groupOf(i), frame.pred[i]!];
    if (group === answer) continue;
    const key = `${group}>${answer}`;
    const m = count.get(key) ?? { group, answer, count: 0 };
    m.count += 1;
    count.set(key, m);
  }
  return [...count.values()].sort((a, b) => b.count - a.count || a.group - b.group || a.answer - b.answer).slice(0, top);
}
