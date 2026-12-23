import type { FlowShape } from "../api";
import { neuronPlate } from "./layout";

/** The figure of the whole network, as a ViT is drawn in its paper: above, the model from the image to
 * the answer; below, one of its blocks opened. Everything is placed here, with no three.js, in units
 * where a plate is 15 or 20 wide; ``x`` grows to the right and ``y`` upwards. */
export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type PieceKey =
  | "image" | "patches" | "tokens" | "stack" | "final" | "answer"
  | "input" | "norm1" | "heads" | "looks" | "sum1" | "norm2" | "neurons" | "sum2";

/** The stops of the walk, in the order the image goes through them. */
export type StopKey = "image" | "patches" | "tokens" | "attention" | "sum1" | "mlp" | "sum2" | "final" | "answer";
export const STOPS: readonly StopKey[] = ["image", "patches", "tokens", "attention", "sum1", "mlp", "sum2", "final", "answer"];

export interface Figure {
  /** Centre and size of each piece. */
  boxes: Record<PieceKey, Box>;
  /** The outline of the opened block. */
  frame: Box;
  /** Height of the residual line, which runs under the block. */
  stream: number;
  /** Grid of the attention heads, and side of each of their maps. */
  heads: { cols: number; rows: number; side: number; pitch: number };
  neurons: { rows: number; cols: number };
  /** Grid of the numbers the classifier reads. */
  final: { rows: number; cols: number };
  /** Centre of each block of the stack. */
  cards: number[];
  /** Height of the bar of each class. */
  classes: number[];
  /** Distance between two of those bars. */
  pitch: number;
}

const UPPER = 15;                 // side of the plates of the model
const LOWER = 20;                 // and of the ones inside the block
const TOP = 0;                    // centre of the upper row
const LOW = -37;                  // centre of the plates of the opened block
export const CARD = { w: 12, map: 11, gap: 0.6, neurons: 7.6 };
/** Longest bar of the answer. */
export const BAR = 7;

/** A grid of ``n`` cells, about as wide as high. */
export function squareGrid(n: number, wide = 1): { rows: number; cols: number } {
  const cols = Math.max(1, Math.ceil(Math.sqrt(n * wide)));
  return { cols, rows: Math.ceil(n / cols) };
}

/** Width and height of a grid inside a square of side ``side``. */
export function inside(side: number, rows: number, cols: number): { w: number; h: number } {
  const k = side / Math.max(rows, cols, 1);
  return { w: cols * k, h: rows * k };
}

export function figure(s: FlowShape, classes: number): Figure {
  const [gh = 1, gw = 1] = s.grid;
  const neurons = neuronPlate(s.units);
  const final = squareGrid(s.dim, 0.75);
  // The upper row, one piece after another.
  const img = inside(UPPER, gh, gw);
  let x = 0;
  const next = (w: number, h: number, gap: number): Box => {
    const b = { x: x + w / 2, y: TOP, w, h };
    x += w + gap;
    return b;
  };
  const image = next(img.w, img.h, 5);
  const patches = next(img.w * 1.1, img.h * 1.1, 5);
  const tokens = next(UPPER * 0.85, UPPER, 5);
  const stack = next(40, CARD.map + CARD.gap + CARD.neurons + 1, 5);
  const last = next(inside(UPPER, final.rows, final.cols).w, UPPER, 5);
  const answer = next(BAR + 27, 19, 0);
  const end = x;
  // The block, spread over the same width.
  const heads = squareGrid(s.heads, s.heads <= 4 ? 1 / s.heads : 0.75);
  const pitch = LOWER / heads.rows;
  const wide = heads.cols * pitch;
  const map = inside(LOWER, gh, gw);
  const plate = inside(LOWER * 1.25, neurons.rows, neurons.cols);
  const sizes: [number, number][] = [[LOWER * 0.85, LOWER], [2, LOWER], [wide, heads.rows * pitch], [map.w, map.h], [2.8, 2.8], [2, LOWER], [plate.w, plate.h], [2.8, 2.8]];
  const free = Math.max(6, (end - 10 - sizes.reduce((n, [w]) => n + w, 0)) / sizes.length);
  let at = 5;
  const [input, norm1, grid, looks, sum1, norm2, unit, sum2] = sizes.map(([w, h], i) => {
    const b = { x: at + w / 2, y: i === 4 || i === 7 ? LOW - 20 : LOW, w, h };
    at += w + free;
    return b;
  }) as [Box, Box, Box, Box, Box, Box, Box, Box];
  const boxes = { image, patches, tokens, stack, final: last, answer, input, norm1, heads: grid, looks, sum1, norm2, neurons: unit, sum2 };
  const right = at + 1;
  const gap = Math.min(4, 19 / Math.max(1, classes));
  return {
    boxes,
    frame: { x: right / 2, y: LOW - 6.5, w: right, h: 40 },
    stream: LOW - 20,
    heads: { ...heads, pitch, side: pitch * 0.9 },
    neurons,
    final,
    cards: Array.from({ length: s.blocks }, (_, b) => stack.x - 16 + (32 * b) / Math.max(1, s.blocks - 1)),
    classes: Array.from({ length: classes }, (_, i) => TOP + ((classes - 1) / 2 - i) * gap),
    pitch: gap,
  };
}

const PIECES: Record<StopKey, PieceKey[]> = {
  image: ["image"],
  patches: ["image", "patches"],
  tokens: ["patches", "tokens"],
  attention: ["norm1", "heads", "looks"],
  sum1: ["input", "looks", "sum1"],
  mlp: ["norm2", "neurons"],
  sum2: ["neurons", "sum2"],
  final: ["stack", "final"],
  answer: ["final", "answer"],
};

/** What has to be in view at a stop (``null``: the whole figure). */
export function boundsAt(f: Figure, stop: StopKey | null): Box {
  const some = stop ? PIECES[stop].map((k) => f.boxes[k]) : [...Object.values(f.boxes), f.frame];
  const [l, r] = [Math.min(...some.map((b) => b.x - b.w / 2)), Math.max(...some.map((b) => b.x + b.w / 2))];
  const [d, u] = [Math.min(...some.map((b) => b.y - b.h / 2)), Math.max(...some.map((b) => b.y + b.h / 2))];
  return { x: (l + r) / 2, y: (d + u) / 2, w: r - l, h: u - d };
}

/** What the class token does with the patches of a block, in one head or in the mean of all: the share
 * of its attention that goes to the ``top`` patches it looks at most, and the most looked at. */
export function looksAt(share: ArrayLike<number>, top: number): { share: number; best: number } {
  const order = Array.from({ length: share.length }, (_, i) => i).sort((a, b) => share[b]! - share[a]!);
  return { best: order[0] ?? 0, share: order.slice(0, top).reduce((n, i) => n + share[i]!, 0) };
}
