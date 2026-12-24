import type { FlowShape } from "../api";
import { tokensOf } from "./data";

/** What the colours of a matrix mean. */
export type Ink = "signed" | "attention" | "neurons";

/** One matrix of a block, placed: ``(x, y)`` is its top left corner and every value a square of side
 * ``cell``, the same for all of them, so sizes can be compared by eye. */
export interface Slab {
  key: string;
  /** Key of the stored array, when several slabs share it (the three parts of ``w_qkv``). */
  source: string;
  weights: boolean;
  ink: Ink;
  rows: number;
  cols: number;
  x: number;
  y: number;
  z: number;
  /** First column of ``source`` this slab shows. */
  offset: number;
  /** The matrices it is computed from. */
  from: string[];
}

export type StepKey = "input" | "norm1" | "qkv" | "attention" | "mix" | "add1" | "norm2" | "neurons" | "mlpOut" | "add2";

export interface BlockLayout {
  cell: number;
  slabs: Slab[];
  /** Arrows between consecutive matrices, and the two residual sums (they go under the rest). */
  arrows: { from: string; to: string; residual: boolean }[];
  steps: { key: StepKey; focus: string[] }[];
}

const SIDE = 10;
const GAP = 3.2;
const LIFT = 1.6;

/** A block drawn as the matrix products it is: tokens are rows in every matrix, and the weights sit
 * on top of what they produce, so the value at row ``t`` and column ``j`` is row ``t`` of the matrix
 * on its left times column ``j`` of the one above. */
export function blockLayout(s: FlowShape): BlockLayout {
  const n = tokensOf(s);
  const cell = SIDE / Math.max(n, s.dim);
  const slabs: Slab[] = [];
  let x = 0;
  const put = (key: string, cols: number, from: string[], ink: Ink = "signed", gap = GAP) => {
    slabs.push({ key, source: key, weights: false, ink, rows: n, cols, x, y: 0, z: 0, offset: 0, from });
    x += cols * cell + gap;
  };
  const above = (key: string, over: string, rows: number, offset = 0, source = key) => {
    const o = slabs.find((q) => q.key === over)!;
    slabs.push({ key, source, weights: true, ink: "signed", rows, cols: o.cols, x: o.x, y: LIFT + rows * cell, z: 0, offset, from: [] });
  };
  put("x", s.dim, []);
  put("ln1", s.dim, ["x"]);
  put("q", s.dim, ["ln1", "w_q"], "signed", 1);
  put("k", s.dim, ["ln1", "w_k"], "signed", 1);
  put("v", s.dim, ["ln1", "w_v"]);
  "qkv".split("").forEach((c, i) => above(`w_${c}`, c, s.dim, i * s.dim, "w_qkv"));
  for (let h = 0; h < s.heads; h++)
    slabs.push({ key: `attn${h}`, source: "attn", weights: false, ink: "attention", rows: n, cols: n, x, y: 0, z: -h * Math.max(0.9, (n * cell) / 6), offset: h, from: ["q", "k"] });
  x += Math.max(n * cell, 5) + GAP;                          // room for its label in wide networks
  put("mixed", s.dim, ["attn", "v"]);
  put("attn_out", s.dim, ["mixed", "w_proj"]);
  above("w_proj", "attn_out", s.dim);
  put("mid", s.dim, ["x", "attn_out"]);
  put("ln2", s.dim, ["mid"]);
  put("hidden", s.units, ["ln2", "w_fc1"], "neurons");
  above("w_fc1", "hidden", s.dim);
  put("mlp_out", s.dim, ["hidden", "w_fc2"]);
  above("w_fc2", "mlp_out", s.units);
  put("out", s.dim, ["mid", "mlp_out"]);
  const chain = ["x", "ln1", "q", "v", "attn0", "mixed", "attn_out", "mid", "ln2", "hidden", "mlp_out", "out"];
  return {
    cell,
    slabs,
    arrows: [
      ...chain.slice(1).map((to, i) => ({ from: chain[i]!, to, residual: false })).filter((a) => a.to !== "v"),
      { from: "x", to: "mid", residual: true },
      { from: "mid", to: "out", residual: true },
    ],
    steps: [
      { key: "input", focus: ["x"] },
      { key: "norm1", focus: ["x", "ln1"] },
      { key: "qkv", focus: ["ln1", "q", "k", "v", "w_q", "w_v"] },
      { key: "attention", focus: ["q", "k", "attn0"] },
      { key: "mix", focus: ["attn0", "mixed", "attn_out", "w_proj"] },
      { key: "add1", focus: ["attn_out", "mid"] },
      { key: "norm2", focus: ["mid", "ln2"] },
      { key: "neurons", focus: ["ln2", "hidden", "w_fc1"] },
      { key: "mlpOut", focus: ["mlp_out"] },
      { key: "add2", focus: ["mlp_out", "out"] },
    ],
  };
}

/** Right edge, bottom edge... of some slabs, as the corners of a box. */
export function boundsOf(l: BlockLayout, keys: string[] | null): { min: [number, number, number]; max: [number, number, number] } {
  const some = keys ? l.slabs.filter((s) => keys.includes(s.key)) : l.slabs;
  return {
    min: [Math.min(...some.map((s) => s.x)), Math.min(...some.map((s) => s.y - s.rows * l.cell)), Math.min(...some.map((s) => s.z))],
    max: [Math.max(...some.map((s) => s.x + s.cols * l.cell)), Math.max(...some.map((s) => s.y)), Math.max(...some.map((s) => s.z))],
  };
}

/** Row and column of the plate where the neurons of a block are drawn (about 4 wide by 3 high). */
export function neuronPlate(units: number): { rows: number; cols: number } {
  const cols = Math.ceil(Math.sqrt((units * 4) / 3) / 8) * 8;
  return { rows: Math.ceil(units / cols), cols };
}

/** A label on the screen, in pixels: the middle of its top edge and its size. */
export interface Tag {
  x: number;
  y: number;
  w: number;
  h: number;
}

const BESIDE = 6;                 // free pixels between two labels side by side
const over = (a: Tag, b: Tag) => Math.abs(a.x - b.x) < (a.w + b.w) / 2 + BESIDE && a.y < b.y + b.h && b.y < a.y + a.h;

/** Which labels touch another one, or something of ``fixed``. */
export function crowded(tags: Tag[], fixed: Tag[] = []): boolean[] {
  return tags.map((a, i) => fixed.some((b) => over(a, b)) || tags.some((b, j) => j !== i && over(a, b)));
}

/** How far down each label goes so that none touches another: from left to right, the one that does not
 * fit goes under those in its way. It is out (``null``) if that takes it further than twice
 * its height, over what is drawn below, or if it touches something of ``fixed``. */
export function stagger(tags: Tag[], fixed: Tag[] = []): (number | null)[] {
  const down: (number | null)[] = tags.map(() => null);
  const placed: Tag[] = [];
  for (const i of tags.map((_, k) => k).sort((a, b) => tags[a]!.x - tags[b]!.x)) {
    const tag = { ...tags[i]! };
    for (let hit = placed.find((b) => over(tag, b)); hit; hit = placed.find((b) => over(tag, b))) tag.y = hit.y + hit.h;
    const moved = tag.y - tags[i]!.y;
    if (moved > 2 * tag.h || fixed.some((b) => over(tag, b))) continue;
    down[i] = moved;
    placed.push(tag);
  }
  return down;
}
