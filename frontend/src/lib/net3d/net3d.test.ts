import { describe, expect, it } from "vitest";
import { brightness, decode, mixValues, patchAttention, tokenPlace, topIndices, transpose, type Matrix } from "./data";
import { blockLayout, neuronPlate } from "./layout";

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
