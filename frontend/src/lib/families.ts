// The families of timm in Explore, without React: how to order them, which have attention and the columns of
// their outline.
import type { ExploreFamily, OutlineRun } from "./api";
import { matches } from "./search";

export type FamilyOrder = "popular" | "top1" | "name";
/** By the attention between positions of the network that is drawn. */
export type Attention = "all" | "some" | "none";

export const depth = (outline: readonly OutlineRun[]): number => outline.reduce((n, r) => n + r.blocks, 0);
export const attending = (outline: readonly OutlineRun[]): number => outline.reduce((n, r) => n + (r.attention ? r.blocks : 0), 0);

/** Null for a network without an outline: nothing is said of it. */
export function attentionOf(outline: readonly OutlineRun[]): Attention | null {
  if (outline.length === 0) return null;
  const n = attending(outline);
  return n === 0 ? "none" : n === depth(outline) ? "all" : "some";
}

const ORDER: Record<FamilyOrder, (a: ExploreFamily, b: ExploreFamily) => number> = {
  popular: (a, b) => b.downloads - a.downloads,
  top1: (a, b) => (b.top1 ?? 0) - (a.top1 ?? 0),
  name: (a, b) => a.label.localeCompare(b.label),
};

export function pickFamilies(families: readonly ExploreFamily[], text: string, order: FamilyOrder, attention: Attention | null): ExploreFamily[] {
  return families
    .filter((f) => matches(text, [f.key, f.label, f.idea, f.face]) && (attention === null || attentionOf(f.outline) === attention))
    .sort((a, b) => ORDER[order](a, b) || a.label.localeCompare(b.label));
}

/** One column per block; a very deep network is thinned evenly so that it fits. */
export function outlineColumns(outline: readonly OutlineRun[], most: number): OutlineRun[] {
  const all = outline.flatMap((r) => Array.from({ length: r.blocks }, () => r));
  if (all.length <= most) return all;
  return Array.from({ length: most }, (_, k) => all[Math.floor((k * all.length) / most)]!);
}
