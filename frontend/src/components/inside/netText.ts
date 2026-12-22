import { t, type TFunction } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import type { FlowShape } from "../../lib/api";
import type { Cell } from "../../lib/net3d/block";
import { tokensOf } from "../../lib/net3d/data";
import { blockLayout, type Slab } from "../../lib/net3d/layout";
import { fmtInt } from "../../lib/format";

/** A stored float16 has about three significant figures: no more are shown. */
export function fmtValue(v: number): string {
  if (!Number.isFinite(v)) return String(v);
  const a = Math.abs(v);
  return v === 0 ? "0" : a >= 100 ? v.toFixed(0) : a >= 1 ? v.toFixed(2) : a >= 0.001 ? v.toFixed(4) : v.toExponential(1);
}

const keyOf = (s: Slab): string => (s.source === "attn" ? "attn" : s.key);

export function matrixLabel(s: Slab, heads: number): { name: string; size: string } {
  return {
    name: t(`net.m.${keyOf(s)}` as MessageKey),
    size: s.source === "attn" ? t("net.sizeHeads", { h: heads, r: s.rows, c: s.cols }) : t("net.size", { r: s.rows, c: s.cols }),
  };
}

/** In words, the operation that gives the value of ``c``. */
export function formulaOf(c: Cell, shape: FlowShape): string {
  const { slab, row, col } = c;
  if (slab.weights) return t("net.f.w", { r: row + 1, c: col + 1 });
  if (slab.source === "attn") return t("net.f.attn", { t: row + 1, s: col + 1, d: shape.dim / shape.heads });
  const key = "qkv".includes(slab.key) ? "qkv" : slab.key;
  const size = shape.dim / shape.heads;
  return t(`net.f.${key}` as MessageKey, { t: row + 1, c: col + 1, h: Math.floor(col / size) + 1 });
}

/** The operations of a block in order: numbered name and what it does, with the sizes of the network. */
export function blockSteps(s: FlowShape, t: TFunction): { name: string; text: string }[] {
  const sizes = {
    n: tokensOf(s), p: s.grid[0]! * s.grid[1]!, d: s.dim, h: s.heads, u: fmtInt(s.units),
    extra: s.n_prefix ? t("net.s.input.extra", { k: s.n_prefix }) : "",
  };
  return blockLayout(s).steps.map(({ key }, i) => ({
    name: `${i + 1}. ${t(`net.s.${key}` as MessageKey)}`,
    text: t(`net.s.${key}.text` as MessageKey, sizes),
  }));
}
