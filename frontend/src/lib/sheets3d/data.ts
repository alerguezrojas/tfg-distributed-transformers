import type { SheetsView } from "../api";
import { keysOf, legend, readImages, type CloudColour, type Frame, type Images } from "../cloud3d/data";
import { decode } from "../net3d/data";

export interface SheetsFrame extends Frame {
  /** ``[block * n + image]``, two values each. */
  xy: Float32Array;
  /** Labels in common with the neighbours after each block, 0-1. */
  score: number[];
  /** How much each block arranges the images otherwise than before training, 0-1. */
  change: (number | null)[] | null;
  kept: number[];
}

export interface Sheets extends Images<SheetsFrame> {
  /** Number of each block, from 1: a very deep network does not show all of them. */
  blocks: number[];
}

export function readSheets(v: SheetsView): Sheets {
  return {
    ...readImages(v),
    blocks: v.shown!,
    frames: v.epochs!.map((e) => ({ ...e, xy: decode(e.xy).data, change: e.same?.map((s) => (s === null ? null : Math.max(0, 1 - s))) ?? null })),
  };
}

/** Lines drawn at most, the colours there are, and images a class needs to have one. */
const MAX_LINES = 14;
const MIN_IMAGES = 3;

export interface Line {
  colour: string;
  of: number[];
}

/** The groups whose middle is followed from sheet to sheet: the rows of the legend, or the one that is chosen. */
export function lines(c: Sheets, frame: SheetsFrame, by: CloudColour, only: number | null): Line[] {
  const rows = legend(c, frame, by).filter((r) => (only === null ? c.single || by === "outcome" : r.key === only));
  const of = new Map<number, number[]>(rows.map((r) => [r.key, []]));
  for (let i = 0; i < c.n; i++) for (const k of keysOf(c, frame, by, i)) of.get(k)?.push(i);
  return rows
    .map((r) => ({ colour: r.colour, of: of.get(r.key)! }))
    .filter((l) => l.of.length >= MIN_IMAGES)
    .sort((a, b) => b.of.length - a.of.length)
    .slice(0, MAX_LINES);
}

/** A block that has changed less than this is as good as it was. */
export const QUIET = 0.1;

/** How many of the first blocks training left as they were; null if it is not known. */
export function quietBlocks(frame: SheetsFrame): number | null {
  if (!frame.change || frame.change.includes(null)) return null;
  const first = frame.change.findIndex((v) => v! >= QUIET);
  return first < 0 ? frame.change.length : first;
}
