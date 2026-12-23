import type { FlowArray, FlowShape } from "../api";

/** Values of an array sent as base64, float16 or float32 (docs/diseno_red3d.md, section 4). */
export interface Matrix {
  shape: number[];
  data: Float32Array;
}

let TABLE: Float32Array | null = null;

/** Every float16 as a float32, by its 16 bits. */
function table(): Float32Array {
  if (TABLE) return TABLE;
  const out = new Float32Array(65536);
  for (let bits = 0; bits < 65536; bits++) {
    const exp = (bits >> 10) & 31;
    const frac = bits & 1023;
    const mag = exp === 0 ? frac * 2 ** -24 : exp === 31 ? (frac ? NaN : Infinity) : (1 + frac / 1024) * 2 ** (exp - 15);
    out[bits] = bits >> 15 ? -mag : mag;
  }
  TABLE = out;
  return out;
}

export function decode(a: FlowArray): Matrix {
  const raw = atob(a.data);
  if (a.dtype === "f4") {
    const bytes = Uint8Array.from(raw, (c) => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return { shape: a.shape, data: Float32Array.from({ length: bytes.length >> 2 }, (_, i) => view.getFloat32(4 * i, true)) };
  }
  const n = raw.length >> 1;
  const lut = table();
  const data = new Float32Array(n);
  for (let i = 0; i < n; i++) data[i] = lut[raw.charCodeAt(2 * i) | (raw.charCodeAt(2 * i + 1) << 8)]!;
  return { shape: a.shape, data };
}

/** Attention over the patches of every block, ``[block * patches + i]``: one head, or their mean. */
export function patchAttention(attn: Matrix, prefix: number, head: number | null): Float32Array {
  const [blocks = 0, heads = 0, tokens = 0] = attn.shape;
  const patches = tokens - prefix;
  const out = new Float32Array(blocks * patches);
  const from = head === null ? 0 : head;
  const to = head === null ? heads : head + 1;
  for (let b = 0; b < blocks; b++)
    for (let h = from; h < to; h++) {
      const row = (b * heads + h) * tokens + prefix;
      for (let i = 0; i < patches; i++) out[b * patches + i]! += attn.data[row + i]! / (to - from);
    }
  return out;
}

/** The same for each head of one block, ``[head * patches + i]``, as brightness up to ``top``. */
export function headAttention(attn: Matrix, prefix: number, block: number, top: number): Float32Array {
  const [, heads = 0, tokens = 0] = attn.shape;
  const patches = tokens - prefix;
  return Float32Array.from({ length: heads * patches }, (_, k) => {
    const v = attn.data[(block * heads + Math.floor(k / patches)) * tokens + prefix + (k % patches)]!;
    return top && v > 0 ? Math.min(1, v / top) : 0;
  });
}

/** The numbers the answer is read from: the class token after the last block, or the mean of the
 * patches in a network without one. */
export function finalValues(out: Matrix, prefix: number, hasCls: boolean): Matrix {
  const [n = 0, dim = 0] = out.shape;
  if (hasCls) return { shape: [1, dim], data: out.data.slice(0, dim) };
  const data = new Float32Array(dim);
  for (let r = prefix; r < n; r++) for (let c = 0; c < dim; c++) data[c]! += out.data[r * dim + c]! / (n - prefix);
  return { shape: [1, dim], data };
}

/** Indices of the ``n`` largest values of ``values[from, from + size)``, relative to ``from``. */
export function topIndices(values: ArrayLike<number>, from: number, size: number, n: number): number[] {
  const best: number[] = [];
  for (let i = 0; i < size; i++) {
    const v = values[from + i]!;
    if (best.length === n && v <= values[from + best[n - 1]!]!) continue;
    let k = best.length;
    while (k > 0 && values[from + best[k - 1]!]! < v) k--;
    best.splice(k, 0, i);
    if (best.length > n) best.pop();
  }
  return best;
}

/** ``A · V`` with the heads side by side, ``[token][dim]``: what the output projection reads. It is
 * not stored (it follows from the two matrices that are). */
export function mixValues(attn: Matrix, v: Matrix): Matrix {
  const [heads = 1, n = 0] = attn.shape;
  const dim = v.shape[1] ?? 0;
  const size = dim / heads;
  const out = new Float32Array(n * dim);
  for (let h = 0; h < heads; h++)
    for (let t = 0; t < n; t++)
      for (let s = 0; s < n; s++) {
        const a = attn.data[(h * n + t) * n + s]!;
        const to = t * dim + h * size;
        const from = s * dim + h * size;
        for (let j = 0; j < size; j++) out[to + j]! += a * v.data[from + j]!;
      }
  return { shape: [n, dim], data: out };
}

export function transpose(m: Matrix): Matrix {
  const [rows = 0, cols = 0] = m.shape;
  const out = new Float32Array(m.data.length);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out[c * rows + r] = m.data[r * cols + c]!;
  return { shape: [cols, rows], data: out };
}

/** The value drawn at full colour: the 99.5th percentile of ``|x|`` over an even subsample. */
export function fullScale(data: Float32Array, from = 0, size = data.length): number {
  const step = Math.max(1, Math.floor(size / 20000));
  const seen: number[] = [];
  for (let i = 0; i < size; i += step) seen.push(Math.abs(data[from + i]!));
  seen.sort((a, b) => a - b);
  return seen[Math.min(seen.length - 1, Math.floor(seen.length * 0.995))] || 1;
}

/** Brightness of everything the overview draws, 0 to 1, for one image at one step. */
export function brightness(
  f: { attn: Matrix; units: Matrix; write: Matrix },
  scales: { attn: number[]; units: number[]; contrib: number[] },
  o: { prefix: number; head: number | null; since: Matrix | null },
): { neurons: Float32Array; patches: Float32Array; contrib: Float32Array } {
  const [blocks = 0, size = 0] = f.units.shape;
  const patches = patchAttention(f.attn, o.prefix, o.head);
  const per = patches.length / Math.max(1, blocks);
  const neurons = new Float32Array(blocks * size);
  const contrib = new Float32Array(blocks * size);
  // A value that is not a number (a network that diverged) stays dark.
  const unit = (v: number, top: number | undefined) => (top && v > 0 ? Math.min(1, v / top) : 0);
  for (let b = 0; b < blocks; b++) {
    for (let j = b * size; j < (b + 1) * size; j++) {
      const v = f.units.data[j]!;
      neurons[j] = unit(o.since ? Math.abs(v - o.since.data[j]!) : v, scales.units[b]);
      contrib[j] = unit(Math.abs(v) * f.write.data[j]!, scales.contrib[b]);
    }
    for (let i = b * per; i < (b + 1) * per; i++) patches[i] = unit(patches[i]!, scales.attn[b]);
  }
  return { neurons, patches, contrib };
}

export const tokensOf = (s: FlowShape): number => s.grid[0]! * s.grid[1]! + s.n_prefix;

/** Where token ``i`` comes from: a patch (row and column, from 1) or a token the model adds. */
export function tokenPlace(s: FlowShape, i: number): { kind: "class" | "register" } | { kind: "patch"; row: number; col: number } {
  if (i < s.n_prefix) return { kind: i === 0 && s.has_cls ? "class" : "register" };
  const p = i - s.n_prefix;
  return { kind: "patch", row: Math.floor(p / s.grid[1]!) + 1, col: (p % s.grid[1]!) + 1 };
}
