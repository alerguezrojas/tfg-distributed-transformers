import { describe, expect, it } from "vitest";
import { brightness, decode, finalValues, headAttention, mixValues, patchAttention, tokenPlace, topIndices, transpose, type Matrix } from "./data";
import { boundsAt, figure, looksAt, STOPS, type Box, type PieceKey } from "./figure";
import { blockLayout, crowded, neuronPlate, stagger } from "./layout";
import { inkPixels } from "./ramps";

const b64 = (bytes: ArrayLike<number>) => btoa(String.fromCharCode(...Array.from(bytes)));
const m = (shape: number[], data: number[]): Matrix => ({ shape, data: Float32Array.from(data) });
const vitTiny = { grid: [14, 14], n_prefix: 1, has_cls: true, dim: 192, heads: 3, units: 768, blocks: 12, params: 5_500_000 };

describe("the values of the network", () => {
  it("read a float16 bit by bit: 1, -2, the smallest subnormal, NaN", () => {
    const d = decode({ shape: [4], dtype: "f2", data: b64(new Uint8Array(Uint16Array.from([0x3c00, 0xc000, 0x0001, 0x7e00]).buffer)) }).data;
    expect([d[0], d[1], d[2]]).toEqual([1, -2, 2 ** -24]);
    expect(d[3]).toBeNaN();
  });

  it("read a float32 whole, however small", () => {
    const d = decode({ shape: [2], dtype: "f4", data: b64(new Uint8Array(Float32Array.from([1e-9, 3.5]).buffer)) }).data;
    expect([...d]).toEqual([Math.fround(1e-9), 3.5]);
  });

  it("average the heads or keep one, without the tokens before the patches", () => {
    const attn = m([1, 2, 3], [0.5, 0.25, 0.25, 0, 0.75, 0.25]);
    expect([...patchAttention(attn, 1, null)]).toEqual([0.5, 0.25]);
    expect([...patchAttention(attn, 1, 1)]).toEqual([0.75, 0.25]);
  });

  it("find the largest values in order", () => {
    expect(topIndices([9, 1, 5, 3, 7], 1, 4, 2)).toEqual([3, 1]);
  });

  it("multiply each head by its own columns of V", () => {
    const attn = m([2, 2, 2], [1, 0, 0, 1, 0, 1, 1, 0]);         // the identity and a swap
    expect([...mixValues(attn, m([2, 2], [1, 2, 3, 4])).data]).toEqual([1, 4, 3, 2]);
  });

  it("transpose", () => {
    expect([...transpose(m([2, 3], [1, 2, 3, 4, 5, 6])).data]).toEqual([1, 4, 2, 5, 3, 6]);
  });

  it("light by the scale of the block, and leave dark what is off or is not a number", () => {
    const f = { attn: m([1, 1, 3], [0.2, 0.4, 0.1]), units: m([1, 4], [-0.1, 1, 8, NaN]), write: m([1, 4], [1, 2, 1, 1]) };
    const scales = { attn: [0.4], units: [4], contrib: [4] };
    const b = brightness(f, scales, { prefix: 1, head: null, since: null });
    expect([...b.neurons]).toEqual([0, 0.25, 1, 0]);
    expect(b.contrib[1]).toBe(0.5);
    expect(b.patches[0]).toBe(1);
    const changed = brightness(f, scales, { prefix: 1, head: null, since: m([1, 4], [1.9, 1, 8, 0]) });
    expect(changed.neurons[0]).toBeCloseTo(0.5);
    expect(changed.neurons[1]).toBe(0);
  });

  it("give each head of a block its own brightness", () => {
    const attn = m([2, 2, 3], [9, 9, 9, 9, 9, 9, 0.5, 0.25, 0.1, 0.3, 0, 0.75]);
    [0.5, 0.2, 0, 1].forEach((v, i) => expect(headAttention(attn, 1, 1, 0.5)[i]).toBeCloseTo(v));
  });

  it("read the answer from the class token, or from the mean of the patches without one", () => {
    const out = m([3, 2], [1, 2, 3, 4, 5, 8]);
    expect([...finalValues(out, 1, true).data]).toEqual([1, 2]);
    expect([...finalValues(out, 1, false).data]).toEqual([4, 6]);
  });

  it("leave empty the cells that were not stored, and paint a stored zero as zero", () => {
    const px = new Uint8Array(12);
    inkPixels(px, 3, "signed", [0, 1], 1);
    expect([...px.slice(0, 3)]).toEqual([24, 28, 33]);
    [255, 204, 226].forEach((v, i) => expect(Math.abs(px[4 + i]! - v)).toBeLessThanOrEqual(1));
    expect([...px.slice(8, 12)]).toEqual([20, 25, 31, 255]);
  });

  it("name the token of a row", () => {
    expect(tokenPlace(vitTiny, 0)).toEqual({ kind: "class" });
    expect(tokenPlace(vitTiny, 15)).toEqual({ kind: "patch", row: 2, col: 1 });
  });
});

describe("the block drawn to scale", () => {
  const l = blockLayout(vitTiny);
  const of = (key: string) => l.slabs.find((s) => s.key === key)!;

  it("has the real size of every matrix", () => {
    expect([of("x").rows, of("x").cols]).toEqual([197, 192]);
    expect([of("attn2").rows, of("attn2").cols]).toEqual([197, 197]);
    expect([of("w_fc1").rows, of("w_fc1").cols]).toEqual([192, 768]);
    expect([of("w_fc2").rows, of("w_fc2").cols]).toEqual([768, 192]);
  });

  it("puts the weights over the matrix they produce, and nothing on top of anything else", () => {
    for (const [w, out] of [["w_q", "q"], ["w_proj", "attn_out"], ["w_fc1", "hidden"], ["w_fc2", "mlp_out"]] as const) {
      expect([of(w).x, of(w).cols]).toEqual([of(out).x, of(out).cols]);
      expect(of(w).y - of(w).rows * l.cell).toBeGreaterThan(of(out).y);
    }
    const row = l.slabs.filter((s) => !s.weights && s.z === 0).sort((a, b) => a.x - b.x);
    row.slice(1).forEach((s, i) => expect(s.x).toBeGreaterThan(row[i]!.x + row[i]!.cols * l.cell));
  });

  it("only refers to matrices that exist", () => {
    const keys = new Set(l.slabs.map((s) => s.key));
    expect(l.steps.flatMap((s) => s.focus).filter((k) => !keys.has(k))).toEqual([]);
    expect(l.arrows.flatMap((a) => [a.from, a.to]).filter((k) => !keys.has(k))).toEqual([]);
  });

  it("has a place for every neuron", () => {
    for (const u of [768, 1536, 3072, 4096]) {
      const { rows, cols } = neuronPlate(u);
      expect(rows * cols).toBeGreaterThanOrEqual(u);
    }
  });
});

describe("the figure of the whole network", () => {
  const sizes = {
    tiny: vitTiny,
    base: { ...vitTiny, dim: 768, heads: 12, units: 3072 },
    huge: { ...vitTiny, grid: [16, 16], dim: 1280, heads: 16, units: 5120, blocks: 32 },
    single: { ...vitTiny, heads: 1, blocks: 1 },
  };
  const upper: PieceKey[] = ["image", "patches", "tokens", "stack", "final", "answer"];
  const lower: PieceKey[] = ["input", "norm1", "heads", "looks", "sum1", "norm2", "neurons", "sum2"];

  it.each(Object.entries(sizes))("puts the pieces of %s in order, none over another, and the block inside its outline", (_, s) => {
    const f = figure(s, 7);
    const edge = (b: Box, side: 1 | -1) => b.x + (side * b.w) / 2;
    for (const row of [upper, lower])
      row.slice(1).forEach((k, i) => expect(edge(f.boxes[k], -1)).toBeGreaterThan(edge(f.boxes[row[i]!], 1) + 2));
    for (const k of lower) {
      expect(edge(f.boxes[k], 1)).toBeLessThan(edge(f.frame, 1));
      expect(f.boxes[k].y - f.boxes[k].h / 2).toBeGreaterThan(f.frame.y - f.frame.h / 2);
    }
    expect(f.cards).toHaveLength(s.blocks);
    expect(f.cards.every(Number.isFinite)).toBe(true);
    expect(f.heads.rows * f.heads.cols).toBeGreaterThanOrEqual(s.heads);
    expect(f.final.rows * f.final.cols).toBeGreaterThanOrEqual(s.dim);
  });

  it("frames every stop inside the whole", () => {
    const f = figure(vitTiny, 7);
    const all = boundsAt(f, null);
    for (const stop of STOPS) {
      const b = boundsAt(f, stop);
      expect(b.w).toBeGreaterThan(0);
      expect(b.w).toBeLessThan(all.w);
    }
  });

  it("measures how much of the attention goes to the most looked-at patches", () => {
    const r = looksAt([0.1, 0.4, 0.05, 0.3], 2);
    expect(r.best).toBe(1);
    expect(r.share).toBeCloseTo(0.7);
  });
});

describe("the labels under the pieces", () => {
  const tag = (x: number, y = 100, w = 60, h = 15) => ({ x, y, w, h });

  it("stay where they are when there is room", () => {
    expect(crowded([tag(0), tag(80)])).toEqual([false, false]);
    expect(stagger([tag(0), tag(80)])).toEqual([0, 0]);
  });

  it("need some free pixels between them, and room for the title too", () => {
    expect(crowded([tag(0), tag(65)])).toEqual([true, true]);
    expect(crowded([tag(0), tag(200)], [tag(0, 110, 80, 16)])).toEqual([true, false]);
  });

  it("go under the one on their left when they would touch it", () => {
    expect(crowded([tag(0), tag(50), tag(200)])).toEqual([true, true, false]);
    expect(stagger([tag(50), tag(0), tag(100)])).toEqual([15, 0, 0]);
  });

  it("are left out rather than drawn far from their piece", () => {
    expect(stagger([tag(0), tag(20), tag(40), tag(50)])).toEqual([0, 15, 30, null]);
  });
});
