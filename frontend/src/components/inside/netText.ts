import { t, type TFunction } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import type { FlowShape } from "../../lib/api";
import { STOPS, type PieceKey, type StopKey } from "../../lib/net3d/figure";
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

const sizesOf = (s: FlowShape) => ({
  n: tokensOf(s), p: s.grid[0]! * s.grid[1]!, gh: s.grid[0]!, gw: s.grid[1]!, d: s.dim, h: s.heads, u: fmtInt(s.units), b: s.blocks,
});

/** Name and size written under each piece of the figure. */
export function pieceText(k: PieceKey, s: FlowShape): { name: string; size?: string } {
  const z = sizesOf(s);
  const tokens = t("net.size", { r: z.n, c: z.d });
  switch (k) {
    case "patches": return { name: t("net.p.patches", z), size: t("net.size", { r: z.gh, c: z.gw }) };
    case "tokens": return { name: t("net.p.tokens"), size: tokens };
    case "input": return { name: t("net.p.input"), size: tokens };
    case "final": return { name: t(s.has_cls ? "net.p.final" : "net.p.finalMean"), size: t("net.p.numbers", z) };
    case "heads": return { name: t(s.heads === 1 ? "net.p.head1" : "net.p.heads", z) };
    case "looks": return { name: t(s.has_cls ? "net.p.looks" : "net.p.looksMean") };
    case "neurons": return { name: t("net.p.neurons", z) };
    case "norm1": case "norm2": return { name: t("net.p.norm") };
    case "sum1": case "sum2": return { name: t("net.p.sum") };
    case "stack": return { name: t("net.p.stack", z) };
    default: return { name: t(`net.p.${k}` as MessageKey) };
  }
}

/** The stops of the walk through the network: numbered name and what happens there. */
export function walkStops(s: FlowShape, t: TFunction): { key: StopKey; name: string; text: string }[] {
  const z = sizesOf(s);
  const own = (key: StopKey) => !s.has_cls && (key === "attention" || key === "tokens" || key === "final");
  return STOPS.map((key, i) => ({
    key,
    name: `${i + 1}. ${t(`net.w.${key}` as MessageKey)}`,
    text: t(`net.w.${key}.text${own(key) ? "Mean" : ""}` as MessageKey, z),
  }));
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
