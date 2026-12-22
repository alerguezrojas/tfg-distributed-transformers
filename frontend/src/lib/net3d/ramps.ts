import type { Ink } from "./layout";

/** Zero is dark in every ramp, so that an empty matrix looks empty. */
const RAMPS: Record<Ink, { neg: number[][]; pos: number[][] }> = {
  signed: { neg: [[24, 28, 33], [38, 128, 118], [176, 240, 228]], pos: [[24, 28, 33], [176, 62, 118], [255, 204, 226]] },
  attention: { neg: [[33, 24, 20], [33, 24, 20], [33, 24, 20]], pos: [[33, 24, 20], [230, 120, 61], [255, 238, 220]] },
  neurons: { neg: [[25, 37, 51], [25, 37, 51], [25, 37, 51]], pos: [[25, 37, 51], [79, 146, 230], [235, 245, 255]] },
};

export const rampCss = (ink: Ink): string => {
  const c = (v: number[]) => `rgb(${v.join(",")})`;
  const { neg, pos } = RAMPS[ink];
  return `linear-gradient(90deg, ${[...(ink === "signed" ? [...neg].reverse() : []), ...pos].map(c).join(", ")})`;
};

/** 511 RGBA colours, from -1 (0) to 1 (510). */
function lookup(ink: Ink): Uint32Array {
  const out = new Uint8Array(511 * 4);
  for (let i = 0; i < 511; i++) {
    const t = (i - 255) / 255;
    const stops = t < 0 ? RAMPS[ink].neg : RAMPS[ink].pos;
    const s = Math.min(1.9999, Math.abs(t) * 2);
    const k = Math.floor(s);
    for (let c = 0; c < 3; c++) out[i * 4 + c] = stops[k]![c]! + (stops[k + 1]![c]! - stops[k]![c]!) * (s - k);
    out[i * 4 + 3] = 255;
  }
  return new Uint32Array(out.buffer);
}

const MADE = new Map<Ink, Uint32Array>();

/** Paints the first ``n`` cells of an RGBA buffer with ``values[from...]`` at full colour at ``top``.
 * Cells without a value (none at all, or past the last one) take a dim flat colour. */
export function inkPixels(px: Uint8Array, n: number, ink: Ink, values: ArrayLike<number> | null, top: number, from = 0): void {
  let lut = MADE.get(ink);
  if (!lut) MADE.set(ink, (lut = lookup(ink)));
  const out = new Uint32Array(px.buffer, px.byteOffset, n);
  const empty = new Uint32Array(new Uint8Array([20, 25, 31, 255]).buffer)[0]!;
  for (let i = 0; i < n; i++) {
    const v = values?.[from + i];
    out[i] = v === undefined ? empty : lut[255 + Math.max(-255, Math.min(255, Math.round((v / top) * 255) || 0))]!;
  }
}
