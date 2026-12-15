// The "Inside the model" block of the Overview: how far each transformer block's activation RMS
// travelled during training. Pure functions (no React), so the numbers can be tested.
import { t } from "../i18n";
import type { EpochMap } from "./api";

/** Name of the map the block uses (``/layer-study``, one row per transformer block). */
export const BLOCK_MAP_KEY = "act_rms";

/** A slab counts as "moving" from this share of the largest travel of the run. */
export const HOT_SHARE = 0.2;

export interface BlockRow {
  /** Row label, 'Block 4' for 'blocks.3'; any other layer keeps its own name. */
  name: string;
  /** One value per epoch; ``null`` where the monitor logged none. */
  values: (number | null)[];
  /** max - min of the row over the epochs; 0 with fewer than two values. */
  travel: number;
  /** ``travel`` over the run's largest travel (1 for the block that moves the most). */
  share: number;
  /** Epoch of the row's maximum, or ``null`` without values. */
  peakEpoch: number | null;
}

export interface BlockStudy {
  rows: BlockRow[];
  epochs: number[];
  /** Largest value of the whole map: the heatmap and its scale are drawn against it. */
  max: number;
  /** Largest travel of any block. */
  maxTravel: number;
}

const finite = (v: number | null | undefined): v is number => v != null && Number.isFinite(v);

/** 'blocks.11' -> 'Block 12': people count blocks from one, as in the rest of the page (``blockNumber``). */
export function blockName(layer: string): string {
  const m = /^(blocks|cls_attn_blocks|blocks_token_only)\.(\d+)$/.exec(layer);
  if (!m) return layer;
  // XCiT and CaiT end in a few layers where only the class token attends.
  return t(m[1] === "blocks" ? "block.n" : "block.clsN", { n: Number(m[2]) + 1 });
}

/** The same inside a sentence the server wrote with the name of the module ('... in blocks.0.'). */
export const namedBlocks = (text: string): string =>
  text.replace(/(?<![\w.])(?:backbone\.)?blocks\.(\d+)\b(?!\.\w)/g, (_, i: string) => t("block.inText", { n: Number(i) + 1 }));

/** Travel of one row: max - min over the epochs.
 *
 * Scale: the *raw* values, linear. The API flags ``act_rms`` as a log map because its colour scale
 * spans decades, but a travel measured on log10 would put a block whose tiny RMS goes from 0.01
 * to 0.02 level with one that goes from 2 to 4, and the slabs would all light up. In raw units a
 * block "travels" in proportion to how much its activations actually moved, and the stack, the
 * heatmap (cell = value / run maximum) and the text all use the same scale, so what is lit in the
 * stack is what is bright in the heatmap. */
export function travelOf(values: (number | null)[]): number {
  const v = values.filter(finite);
  return v.length < 2 ? 0 : Math.max(...v) - Math.min(...v);
}

/** The block rows of an ``act_rms`` map, or ``null`` when the block must not be shown (no map,
 * no layers or no finite value). */
export function blockStudy(map: EpochMap | undefined): BlockStudy | null {
  if (!map || !map.layers.length || !map.epochs.length) return null;
  const all = map.values.flat().filter(finite);
  if (!all.length) return null;
  const max = Math.max(...all);
  const travels = map.values.map(travelOf);
  const maxTravel = Math.max(...travels);
  const rows = map.layers.map<BlockRow>((layer, i) => {
    const values = map.values[i] ?? [];
    const peak = values.reduce<number | null>((best, v, j) => (finite(v) && (best === null || v > (values[best] as number)) ? j : best), null);
    return {
      name: blockName(layer),
      values,
      travel: travels[i] ?? 0,
      share: maxTravel > 0 ? (travels[i] ?? 0) / maxTravel : 0,
      peakEpoch: peak === null ? null : (map.epochs[peak] ?? null),
    };
  });
  return { rows, epochs: map.epochs, max, maxTravel };
}

/** Value of a heatmap cell as a share (0-1) of the run's maximum. */
export function cellShare(v: number | null, max: number): number {
  return finite(v) && max > 0 ? Math.min(Math.max(v / max, 0), 1) : 0;
}

/** Colour at ``t`` (0-1) along ``stops`` (RGB triples), as 'rgb(r,g,b)'. */
export function rampRgb(stops: readonly (readonly [number, number, number])[], t: number): string {
  const last = stops.length - 1;
  const s = Math.min(last - 1e-9, Math.max(0, t) * last);
  const k = Math.floor(s);
  const f = s - k;
  const a = stops[k] ?? stops[0]!;
  const b = stops[k + 1] ?? a;
  return `rgb(${[0, 1, 2].map((q) => Math.round(a[q]! + (b[q]! - a[q]!) * f)).join(",")})`;
}

/** Dark to light through warm tones, apart from the pinks and purples of the stained tissue it is
 * drawn over: the ramp of the maps on the image viewer, in both themes. */
export const SLAB_RAMP = [
  [38, 28, 24],
  [140, 58, 44],
  [224, 122, 66],
  [244, 203, 116],
  [255, 250, 226],
] as const;

/** The same ramp as hex stops, for the pixel maps and the CSS gradients. */
export const SLAB_HEX: string[] = SLAB_RAMP.map((c) => `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`);

/** 'Blocks 0 to 9', 'Block 4', 'Blocks 1, 3 and 7 to 9' from a sorted list of block numbers. */
function listBlocks(names: string[]): string {
  const nums = names.map((n) => /^(?:Block|Bloque) (\d+)$/.exec(n)?.[1]);
  if (nums.some((n) => n === undefined)) return names.length === 1 ? names[0]! : t("block.layers", { n: names.length });
  const ns = nums.map(Number).sort((a, b) => a - b);
  const runs: string[] = [];
  for (let i = 0; i < ns.length; ) {
    let j = i;
    while (ns[j + 1] === ns[j]! + 1) j++;
    if (j - i >= 2) runs.push(t("block.range", { from: ns[i] ?? "", to: ns[j] ?? "" }));
    else runs.push(...ns.slice(i, j + 1).map(String));
    i = j + 1;
  }
  const text = runs.length > 1 ? `${runs.slice(0, -1).join(", ")} ${t("common.and")} ${runs[runs.length - 1]}` : runs[0]!;
  return `${t(ns.length === 1 ? "block.one" : "block.many")} ${text}`;
}

/** The text under the title of the block, written from the data: which blocks travel the most
 * and at which epoch each peaks, and which barely move. Nothing is assumed about the model. */
export function describeTravel(s: BlockStudy): string {
  if (!(s.maxTravel > 0)) return t("block.none");
  const ranked = [...s.rows].filter((r) => r.travel > 0).sort((a, b) => b.travel - a.travel);
  const hot = ranked.filter((r) => r.share > HOT_SHARE).slice(0, 3);
  const calm = s.rows.filter((r) => r.share <= HOT_SHARE);
  const peak = (r: BlockRow) => (r.peakEpoch == null ? "" : t("block.peak", { epoch: r.peakEpoch }));
  const [first, ...rest] = hot;
  const named = (r: BlockRow) => {
    const n = /^(?:Block|Bloque) (\d+)$/.exec(r.name)?.[1];
    return n === undefined ? r.name : t("block.inText", { n });
  };
  const lead = named(first!);
  let text = t("block.lead", { name: lead.charAt(0).toUpperCase() + lead.slice(1), peak: peak(first!) });
  if (rest.length) text += `; ${rest.map((r) => t("block.follows", { name: named(r), peak: peak(r) })).join("; ")}`;
  text += ".";
  if (calm.length) text += ` ${t(calm.length === 1 ? "block.barely1" : "block.barelyN", { blocks: listBlocks(calm.map((r) => r.name)) })}`;
  return text;
}
