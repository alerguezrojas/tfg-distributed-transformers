import type { RunRow } from "./api";
import { datasetName, modelName } from "./names";

export type SortKey = "started_at" | "dataset" | "env" | "state" | "best_val" | "test" | "duration_s";
export type SortDir = "asc" | "desc";

export interface RunFilter {
  text: string;
  dataset: string; // "" = all
  state: string; // "" = all
  tag: string; // "" = all
}

export const NO_FILTER: RunFilter = { text: "", dataset: "", state: "", tag: "" };

/** The filter as it goes in the address of the page (`?q=&dataset=&state=&tag=`), only what is set. */
const PARAMS: Record<keyof RunFilter, string> = { text: "q", dataset: "dataset", state: "state", tag: "tag" };

export function filterFrom(search: URLSearchParams): RunFilter {
  const read = (k: keyof RunFilter) => search.get(PARAMS[k]) ?? "";
  return { text: read("text"), dataset: read("dataset"), state: read("state"), tag: read("tag") };
}

export function filterParams(f: RunFilter): Record<string, string> {
  return Object.fromEntries((Object.keys(PARAMS) as (keyof RunFilter)[]).filter((k) => f[k]).map((k) => [PARAMS[k], f[k]]));
}

/** The tags typed in one line, separated by commas. */
export function parseTags(text: string): string[] {
  return text.split(",").map((x) => x.trim().replace(/^#+/, "").trim()).filter(Boolean);
}

/** Runs matching the free text (title, model, dataset, env, verdict, the user's note and tags: by id and by readable name,
 * so 'vit_base' and 'ViT-B' both find a ViT-B/16) and the selectors. */
export function filterRuns(runs: RunRow[], f: RunFilter): RunRow[] {
  const words = f.text.toLowerCase().split(/\s+/).filter(Boolean);
  return runs.filter((r) => {
    if (f.dataset && r.dataset !== f.dataset) return false;
    if (f.state && r.state !== f.state) return false;
    if (f.tag && !(r.tags ?? []).includes(f.tag)) return false;
    const hay = `${r.title} ${r.model} ${modelName(r.model)} ${r.dataset} ${datasetName(r.dataset)} ${r.env} ${r.verdict} ${r.user_note ?? ""} ${(r.tags ?? []).join(" ")}`.toLowerCase();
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

/** The runs that are training right now, newest first (the order the API lists them in). */
export function runningRuns(runs: RunRow[]): RunRow[] {
  return runs.filter((r) => r.state === "running");
}

/** What the "Running now" block says of a run: epochs done of the planned ones (a fraction from 0
 * to 1, null when the plan is unknown), the time so far and, once an epoch is done, a linear
 * estimate of the whole run. Nothing is invented: a missing figure stays null. */
export function runProgress(run: RunRow): {
  done: number;
  total: number | null;
  fraction: number | null;
  elapsed: number | null;
  estimate: number | null;
} {
  const total = run.planned_epochs ?? null;
  const done = run.epochs_done;
  const fraction = total ? Math.min(1, done / total) : null;
  const elapsed = run.duration_s ?? null;
  const estimate = elapsed != null && total && done > 0 && done < total ? (elapsed / done) * total : null;
  return { done, total, fraction, elapsed, estimate };
}

export interface Score {
  id: string;
  value: number;
  /** The best of the dataset when it finished: the steps by which the record went up. */
  record: boolean;
}

/** Every score of a dataset in the metric it is ranked by, in the order the runs were made. */
export function scoresOf(runs: RunRow[], dataset: string, metric: string): Score[] {
  let top = -Infinity;
  return runs
    .filter((r) => r.dataset === dataset && r.metric_name === metric && r.best_val != null)
    .sort((a, b) => (a.started_at < b.started_at ? -1 : 1))
    .map((r) => {
      const record = r.best_val! > top;
      if (record) top = r.best_val!;
      return { id: r.id, value: r.best_val!, record };
    });
}

/** Points of a small line drawing, in a box of ``w`` x ``h`` with ``pad`` around, from its own
 * lowest value to its highest; a flat line goes through the middle. */
export function linePoints(values: number[], w: number, h: number, pad = 3): [number, number][] {
  const lo = Math.min(...values);
  const range = Math.max(...values) - lo;
  const step = values.length > 1 ? (w - 2 * pad) / (values.length - 1) : 0;
  return values.map((v, i) => [
    values.length > 1 ? pad + i * step : w / 2,
    range > 0 ? h - pad - ((v - lo) / range) * (h - 2 * pad) : h / 2,
  ]);
}

/** Rows in their order, split wherever the day they started changes. */
export function byDay(runs: RunRow[]): { day: string; runs: RunRow[] }[] {
  const days: { day: string; runs: RunRow[] }[] = [];
  for (const r of runs) {
    const day = r.started_at.slice(0, 10);
    if (days.at(-1)?.day !== day) days.push({ day, runs: [] });
    days.at(-1)!.runs.push(r);
  }
  return days;
}

/** What a note says, without its explanation ("Overfitting since epoch 12"): the table has one
 * line per run, and the whole sentence is on the page of the run. */
export function noteHead(note: string): string {
  return note.split(/ \(|;|,? (?:while|mientras) /, 1)[0] ?? note;
}
