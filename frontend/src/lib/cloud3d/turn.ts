/** Turns that keep a drawing recognisable. The axes of a map of the images come from the last epoch: while a run trains
 * each new one changes them, and the same images would jump to another side of the canvas. */

/** Row by row, ``dims`` by ``dims``. */
export type Turn = Float64Array;

const ROUNDS = 60;

/** The inverse, or null if it has none (Gauss-Jordan). */
function inverse(m: Float64Array, d: number): Float64Array | null {
  const a = m.slice();
  const out = new Float64Array(d * d);
  for (let i = 0; i < d; i++) out[i * d + i] = 1;
  for (let c = 0; c < d; c++) {
    let p = c;
    for (let r = c + 1; r < d; r++) if (Math.abs(a[r * d + c]!) > Math.abs(a[p * d + c]!)) p = r;
    const v = a[p * d + c]!;
    if (Math.abs(v) < 1e-9) return null;
    for (const t of [a, out]) {
      for (let k = 0; k < d; k++) {
        const x = t[p * d + k]!;
        t[p * d + k] = t[c * d + k]!;
        t[c * d + k] = x / v;
      }
    }
    for (let r = 0; r < d; r++) {
      const f = a[r * d + c]!;
      if (r === c || f === 0) continue;
      for (const t of [a, out]) for (let k = 0; k < d; k++) t[r * d + k]! -= f * t[c * d + k]!;
    }
  }
  return out;
}

/** The turn (mirrored if need be) that takes the points ``from`` the closest it can to ``to``: orthogonal Procrustes, by the
 * polar decomposition of their product (Higham, 1986). Null if the points do not settle it. */
export function turnTo(from: Float32Array, to: Float32Array, dims: number): Turn | null {
  if (from.length !== to.length) return null;
  let q: Turn = new Float64Array(dims * dims);
  for (let i = 0; i < from.length; i += dims) for (let a = 0; a < dims; a++) for (let b = 0; b < dims; b++) q[a * dims + b]! += from[i + a]! * to[i + b]!;
  const size = Math.max(...q.map(Math.abs));
  if (!(size > 0) || !Number.isFinite(size)) return null;
  // A trace of the identity: a map that is flat along one of its axes leaves that one as it is.
  q = q.map((v, i) => v / size + (i % (dims + 1) === 0 ? 1e-6 : 0));
  for (let r = 0; r < ROUNDS; r++) {
    const back = inverse(q, dims);
    if (!back) return null;
    let moved = 0;
    const next = new Float64Array(q.length);
    for (let a = 0; a < dims; a++) for (let b = 0; b < dims; b++) {
      next[a * dims + b] = (q[a * dims + b]! + back[b * dims + a]!) / 2;
      moved = Math.max(moved, Math.abs(next[a * dims + b]! - q[a * dims + b]!));
    }
    q = next;
    if (moved < 1e-10) return q;
  }
  return null;
}

/** Points turned; the same ones without a turn. */
export function turned(points: ArrayLike<number>, turn: Turn | null, dims: number): Float32Array {
  const out = Float32Array.from(points);
  if (!turn) return out;
  for (let i = 0; i < out.length; i += dims) {
    for (let b = 0; b < dims; b++) {
      let v = 0;
      for (let a = 0; a < dims; a++) v += points[i + a]! * turn[a * dims + b]!;
      out[i + b] = v;
    }
  }
  return out;
}
