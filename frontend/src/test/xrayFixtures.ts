import type { XrayAttention, XrayIndex, XrayModule, XraySample, XrayStep } from "../lib/api";

// A ViT radiograph of 2 images, 3 blocks and 2 heads on a 4 x 4 grid, as the API serves it
// (the shapes of docs/diseno_radiografia.md; the numbers are made up but follow the contract).
export const B = 3;
export const H = 2;
export const GRID = 4;
export const KEYS = 2;
const PIXEL = 1 as const;
const BLOCKS = ["backbone.blocks.0", "backbone.blocks.1", "backbone.blocks.2"];

const map = (peak: number, at: [number, number], gh = GRID, gw = GRID): number[][] =>
  Array.from({ length: gh }, (_, r) => Array.from({ length: gw }, (_, c) => (r === at[0] && c === at[1] ? peak : peak / 10)));

/** A radiograph on a 4 x 6 grid (not square, so a transposed reading shows): the index, the sample
 * and the attention rows, with the keys added up on 4 x 3 cells of 1 x 2 patches. */
export const RECT = { gh: 4, gw: 6 };
export function xrayIndexRect(): XrayIndex {
  return xrayIndex({ grid: [RECT.gh, RECT.gw], query_index: [7, 10, 13, 16], key_grid: [4, 3] });
}
export function xraySampleRect(): XraySample {
  const m = (peak: number, at: [number, number]) => map(peak, at, RECT.gh, RECT.gw);
  return xraySample({
    grid: [RECT.gh, RECT.gw],
    token_norm: [m(1, [0, 0]), m(2, [1, 1]), m(4, [2, 5])],
    token_change: [m(0.5, [0, 1]), m(0.25, [1, 2]), m(0.125, [2, 3])],
    attn_cls: [0, 1, 2].map(() => [m(0.2, [1, 4]), m(0.1, [3, 3])]),
    rollout: m(0.3, [3, 0]),
  });
}
export function xrayAttentionRect(): XrayAttention {
  return xrayAttention({ grid: [RECT.gh, RECT.gw], keys: [4, 3], query_index: [7, 10, 13, 16], maps: [0, 1, 2, 3].map(() => map(0.5, [0, 2], 4, 3)) });
}

export function xrayIndex(over: Partial<XrayIndex> = {}): XrayIndex {
  return {
    available: true,
    reason: null,
    classes: ["benign", "low", "high"],
    task: "multiclass",
    sample_epochs: [1, 3],
    step_epochs: [2, 3],
    samples: [
      { index: 0, pos: 0, label: [0], thumbnail: null },
      { index: 1, pos: 5, label: [2], thumbnail: null },
    ],
    blocks: BLOCKS,
    grid: [GRID, GRID],
    heads: H,
    has_attention: true,
    attn_query: "cls",
    attention_rows: PIXEL,
    query_index: [5, 10],
    key_grid: [KEYS, KEYS],
    notes: [],
    timer: "cuda_event",
    ...over,
  };
}

/** The sample of ``s`` (0 or 1): the maps peak where the block number says, so a test can tell them apart. */
export function xraySample(over: Partial<XraySample> = {}): XraySample {
  return {
    epoch: 3,
    sample: 0,
    pos: 0,
    classes: ["benign", "low", "high"],
    label: [0],
    pred: [2],
    probs: [0.1, 0.2, 0.7],
    blocks: BLOCKS,
    grid: [GRID, GRID],
    token_norm: [map(1, [0, 0]), map(2, [1, 1]), map(4, [2, 2])],
    token_change: [map(0.5, [0, 1]), map(0.25, [1, 2]), map(0.125, [2, 3])],
    attn_cls: [0, 1, 2].map((b) => [map(0.2 * (b + 1), [b, 0]), map(0.1, [3, 3])]),
    attn_prefix: [0, 1, 2].map(() => [0.1, 0.1]),
    rollout: map(0.3, [3, 0]),
    attn_query: "cls",
    ...over,
  };
}

export function xrayAttention(over: Partial<XrayAttention> = {}): XrayAttention {
  return {
    epoch: 3,
    sample: 0,
    block: 2,
    head: 0,
    grid: [GRID, GRID],
    keys: [KEYS, KEYS],
    query_index: [5, 10],
    maps: [[[0.4, 0.1], [0.1, 0.4]], [[0.7, 0.1], [0.1, 0.1]]],
    ...over,
  };
}

const stat = (rms: number) => ({ mean: 0.1, std: 1, rms, min: -2, max: 3, zero_frac: 0.02 });

function mod(name: string, kind: string, block: number, fwd: number, over: Partial<XrayModule> = {}): XrayModule {
  return {
    name, kind, block, act: stat(1.5), hist: [1, 4, 9, 4, 1], units_off: null, grad_rms: 0.002, w_rms: 0.05, wgrad_rms: 0.0004, fwd_ms: fwd, ...over,
  };
}

export function xrayStep(over: Partial<XrayStep> = {}): XrayStep {
  return {
    epoch: 3,
    batch: 10,
    timer: "cuda_event",
    step_ms: 30,
    measured_ms: 20.6,
    overhead_ms: null,
    outside_ms: 9.4,
    bins: 5,
    blocks: [
      { name: BLOCKS[0]!, fwd_ms: 2.5, bwd_ms: 4, leaf_fwd_ms: 1.75 },
      { name: BLOCKS[1]!, fwd_ms: 4, bwd_ms: 6, leaf_fwd_ms: 3 },
      { name: BLOCKS[2]!, fwd_ms: 1.5, bwd_ms: 2, leaf_fwd_ms: 1 },
    ],
    modules: [
      mod("backbone.patch_embed.proj", "Conv2d", -1, 0.5),
      mod("backbone.blocks.0.attn.qkv", "Linear", 0, 1.5),
      mod("backbone.blocks.0.mlp.act", "GELU", 0, 0.25, { units_off: 0.15, w_rms: null, wgrad_rms: null }),
      mod("backbone.blocks.1.attn.qkv", "Linear", 1, 3),
      mod("backbone.blocks.2.attn.qkv", "Linear", 2, 1),
      mod("head", "Linear", -1, 0.125),
    ],
    ...over,
  };
}
