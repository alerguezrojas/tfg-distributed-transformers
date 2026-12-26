import type { DuelView } from "./api";
import { readImages, type Images } from "./cloud3d/data";
import { decode } from "./net3d/data";

/** Who answers an image well (``who`` of the API). */
export const BOTH = 0, FIRST = 1, SECOND = 2, NEITHER = 3;

export interface Duel {
  images: Omit<Images, "frames">;
  /** How much lower the error of the first is, from -1 to 1. */
  lead: Float32Array;
  who: number[];
  /** Images of each kind. */
  count: number[];
}

export function readDuel(v: DuelView): Duel {
  const count = [0, 0, 0, 0];
  for (const w of v.who!) count[w]! += 1;
  return { images: readImages(v as Parameters<typeof readImages>[0]), lead: decode(v.lead!).data, who: v.who!, count };
}

/** Colour of each image by who answers it well, and the ones that stand out. */
export function paintDuel(who: number[], colours: string[], only: number | null): { colours: Float32Array; lit: Uint8Array } {
  const rgb = colours.map((hex) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16) / 255));
  return { colours: Float32Array.from(who.flatMap((w) => rgb[w]!)), lit: Uint8Array.from(who, (w) => (only === null || only === w ? 1 : 0)) };
}

/** From this probability down, a difference is not put down to chance. */
export const RARE = 0.05;

/** A probability in words that can be read: never "0 %". */
export function rarely(p: number): string {
  return p < 0.01 ? "<\u00a01\u00a0%" : `${Math.round(100 * p)}\u00a0%`;
}
