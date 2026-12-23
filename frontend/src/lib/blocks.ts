// How the transformer blocks are named on the page, and the ramp of the maps drawn over an image.
import { t } from "../i18n";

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

/** Dark to light through warm tones, apart from the pinks and purples of the stained tissue it is
 * drawn over: the ramp of the maps on the image viewer, in both themes. */
const SLAB_RAMP = [
  [38, 28, 24],
  [140, 58, 44],
  [224, 122, 66],
  [244, 203, 116],
  [255, 250, 226],
] as const;

/** The ramp as hex stops, for the pixel maps and the CSS gradients. */
export const SLAB_HEX: string[] = SLAB_RAMP.map((c) => `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`);
