// Datasets of Hugging Face in Explore, without React: addresses, sizes and how the classes are split.
import { t } from "../i18n";
import type { HubDataset, HubLabel } from "./api";
import { fmtInt } from "./format";

/** Pictures on a card and on the page of a dataset (``CARD_PICTURES`` and ``SAMPLES`` of src/explore/hub.py). */
export const CARD_PICTURES = 4;
export const SAMPLES = 12;

/** A small copy served by this machine; ``spread`` for the ones taken from all along the dataset. */
export const hubPictureUrl = (dataset: string, k: number, spread = false) =>
  `/api/explore/hub/picture?${new URLSearchParams({ dataset, k: String(k), ...(spread ? { spread: "true" } : {}) })}`;

/** What to try first: the word sent is in English, where nearly everything is described. */
export const TOPICS = [
  ["hub.topic.skin", "skin lesion"],
  ["hub.topic.histology", "histopathology"],
  ["hub.topic.xray", "chest x-ray"],
  ["hub.topic.satellite", "satellite"],
  ["hub.topic.plants", "plant disease"],
  ["hub.topic.food", "food"],
  ["hub.topic.flowers", "flowers"],
  ["hub.topic.galaxies", "galaxy"],
] as const;

/** "1,000 to 10,000": what its author declares, not a count. */
export function declaredSize(d: Pick<HubDataset, "at_least" | "at_most">): string {
  if (d.at_least != null && d.at_most != null) return t("hub.size.range", { from: fmtInt(d.at_least), to: fmtInt(d.at_most) });
  if (d.at_most != null) return t("hub.size.under", { n: fmtInt(d.at_most) });
  if (d.at_least != null) return t("hub.size.over", { n: fmtInt(d.at_least) });
  return t("hub.size.none");
}

export interface ClassBar {
  name: string;
  count: number | null;
  /** Its bar, from 0 to 1, against the largest class. */
  share: number;
}

/** The classes by size, the largest first; without counts, in their own order. */
export function classBars(label: HubLabel): ClassBar[] {
  const most = Math.max(...label.classes.map((c) => c.count ?? 0), 1);
  const bars = label.classes.map((c) => ({ name: c.name, count: c.count, share: (c.count ?? 0) / most }));
  return bars.every((b) => b.count == null) ? bars : bars.sort((a, b) => (b.count ?? 0) - (a.count ?? 0));
}
