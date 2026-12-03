import type { RunRow } from "./api";

export type SortKey = "started_at" | "dataset" | "env" | "state" | "best_val" | "test" | "duration_s";
export type SortDir = "asc" | "desc";

export interface RunFilter {
  text: string;
  dataset: string; // "" = all
  state: string; // "" = all
}

export const NO_FILTER: RunFilter = { text: "", dataset: "", state: "" };

/** Runs matching the free text (title, model, dataset, env, verdict) and the two selectors. */
export function filterRuns(runs: RunRow[], f: RunFilter): RunRow[] {
  const words = f.text.toLowerCase().split(/\s+/).filter(Boolean);
  return runs.filter((r) => {
    if (f.dataset && r.dataset !== f.dataset) return false;
    if (f.state && r.state !== f.state) return false;
    const hay = `${r.title} ${r.model} ${r.dataset} ${r.env} ${r.verdict}`.toLowerCase();
    return words.every((w) => hay.includes(w));
  });
}

/** Columns whose number is in the run's own metric (QWK, AUC, F1): runs of different metrics
 * are not comparable, so these sort within each metric. */
export const PER_METRIC_KEYS: SortKey[] = ["best_val", "test"];

/** Metrics present in ``runs`` (sorted), when sorting by ``key`` would mix more than one. */
export function mixedMetrics(runs: RunRow[], key: SortKey): string[] {
  if (!PER_METRIC_KEYS.includes(key)) return [];
  const names = distinct(
    runs.filter((r) => r[key] != null),
    (r) => r.metric_name,
  );
  return names.length > 1 ? names : [];
}

/** Sorted copy. Missing values go last whatever the direction. The metric columns sort within
 * each metric (groups in alphabetical order), never across them. */
export function sortRuns(runs: RunRow[], key: SortKey, dir: SortDir): RunRow[] {
  const sign = dir === "asc" ? 1 : -1;
  const grouped = PER_METRIC_KEYS.includes(key);
  return [...runs].sort((a, b) => {
    const x = a[key];
    const y = b[key];
    if (x == null && y == null) return 0;
    if (x == null) return 1;
    if (y == null) return -1;
    if (grouped && a.metric_name !== b.metric_name) return a.metric_name < b.metric_name ? -1 : 1;
    if (x < y) return -sign;
    if (x > y) return sign;
    return 0;
  });
}

/** 'vit_base, AMP, 512 px (1 Dec 10:00)' -> name 'vit_base', details 'AMP, 512 px' (the date is
 * a column of its own). */
export function splitTitle(title: string): { name: string; details: string } {
  const bare = title.replace(/\s*\([^()]*\)\s*$/, "");
  const cut = bare.indexOf(", ");
  return cut < 0 ? { name: bare, details: "" } : { name: bare.slice(0, cut), details: bare.slice(cut + 2) };
}

export function distinct(runs: RunRow[], pick: (r: RunRow) => string): string[] {
  return [...new Set(runs.map(pick))].sort();
}
