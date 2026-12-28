// Logic of the Compare page that needs no React: the selection that lives in the URL, the names
// of runs and series, the sentence template, differences against a reference and CSV downloads.
import type { CompareCurveSet, CompareView, RunRow } from "./api";
import { datasetName, modelName } from "./names";
import { splitTitle } from "./runs";

/** Runs a comparison takes at most (the API refuses more). */
export const MAX_RUNS = 12;

/** Everything the person chose; it all lives in the URL so a comparison can be linked. */
export interface CompareState {
  dataset: string;
  /** The runs asked for, or null when the URL does not say (the page then picks a default). */
  runs: string[] | null;
  /** A run of the reference series, or null for none. */
  ref: string | null;
  /** True: average the seeds, false: keep every run, null: average when there are seeds. */
  aggregate: boolean | null;
  /** Run the speedup is measured against, or null for the default. */
  baseline: string | null;
}

export const EMPTY_STATE: CompareState = { dataset: "", runs: null, ref: null, aggregate: null, baseline: null };

export function parseCompare(search: URLSearchParams): CompareState {
  const runs = search.has("runs")
    ? [...new Set((search.get("runs") ?? "").split(",").map((s) => s.trim()).filter(Boolean))].slice(0, MAX_RUNS)
    : null;
  const agg = search.get("agg");
  return {
    dataset: search.get("dataset") ?? "",
    runs,
    ref: search.get("ref") || null,
    aggregate: agg === "1" ? true : agg === "0" ? false : null,
    baseline: search.get("base") || null,
  };
}

/** The query string of ``state`` over the parameters of ``keep`` that are not the page's own
 * (``?theme=``). Ids are written as they are, so a link reads ``?runs=a,b,c``. */
export function compareSearch(state: CompareState, keep: URLSearchParams = new URLSearchParams()): string {
  const own = new Set(["dataset", "runs", "ref", "agg", "base"]);
  // Of another dataset, what was being looked at in "Image by image" is other images.
  if (keep.has("dataset") && keep.get("dataset") !== state.dataset) for (const k of ["first", "second", "map", "only", "pos"]) own.add(k);
  const parts: string[] = [];
  for (const [k, v] of keep) if (!own.has(k)) parts.push(`${encodeURIComponent(k)}=${encodeURIComponent(v)}`);
  if (state.dataset) parts.push(`dataset=${encodeURIComponent(state.dataset)}`);
  if (state.runs) parts.push(`runs=${state.runs.map(encodeURIComponent).join(",")}`);
  if (state.ref) parts.push(`ref=${encodeURIComponent(state.ref)}`);
  if (state.aggregate !== null) parts.push(`agg=${state.aggregate ? 1 : 0}`);
  if (state.baseline) parts.push(`base=${encodeURIComponent(state.baseline)}`);
  return parts.length ? `?${parts.join("&")}` : "";
}

/** The link of the Compare page for these runs (the "Compare" button of the Runs page). */
export function compareHref(ids: string[]): string {
  return `/compare${compareSearch({ ...EMPTY_STATE, runs: ids })}`;
}

// -- Choosing runs ------------------------------------------------------------------------------

/** The dataset of the newest run (the first one the API lists). */
export function defaultDataset(rows: RunRow[]): string {
  return [...rows].sort((a, b) => b.started_at.localeCompare(a.started_at))[0]?.dataset ?? "";
}

/** Runs of one dataset, newest first. */
export function runsOfDataset(rows: RunRow[], dataset: string): RunRow[] {
  return rows.filter((r) => r.dataset === dataset).sort((a, b) => b.started_at.localeCompare(a.started_at));
}

/** What to compare when the URL says nothing: the latest session (runs of the newest run's
 * environment and day, at most ``MAX_RUNS``), or its two newest runs if the session is one run.
 * Runs with no finished epoch have nothing to compare and are left out. */
export function defaultRuns(rows: RunRow[], dataset: string): string[] {
  const pool = runsOfDataset(rows, dataset).filter((r) => r.epochs_done > 0);
  const latest = pool[0];
  if (!latest) return [];
  const day = latest.started_at.slice(0, 10);
  const session = pool.filter((r) => r.env === latest.env && r.started_at.slice(0, 10) === day).slice(0, MAX_RUNS);
  return (session.length >= 2 ? session : pool.slice(0, 2)).map((r) => r.id);
}

/** A run as the selector shows it: 'ViT-B/16, ddp, AMP, seed 43'. */
export function runChoiceLabel(r: Pick<RunRow, "title" | "model" | "dataset">): string {
  const { details } = splitTitle(r.title);
  return [r.model ? modelName(r.model) : datasetName(r.dataset), details].filter(Boolean).join(", ");
}

/** Does the run match the words typed in the selector (name, details, environment, date)? */
export function matchesQuery(r: RunRow, query: string): boolean {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const hay = `${runChoiceLabel(r)} ${r.title} ${r.model} ${r.env} ${r.mode}`.toLowerCase();
  return words.every((w) => hay.includes(w));
}

// -- Names ----------------------------------------------------------------------------------------

interface Named {
  model: string;
  parts: string[];
  started: string;
}

function nameParts(x: Pick<Named, "model" | "parts">, dataset: string): string[] {
  return [x.model ? modelName(x.model) : datasetName(dataset), ...x.parts];
}

/** Names of a list, adding the start date to the ones that came out identical. */
function disambiguate(names: string[], started: string[]): string[] {
  return names.map((n, i) => (names.filter((m) => m === n).length > 1 && started[i] ? `${n} (${started[i]})` : n));
}

/** Names of the series for charts and tables: 'ViT-B/16, ddp, AMP, seed 43' (a seed group
 * 'ViT-B/16, ddp, AMP × 3'). Two identical ones get their date. */
export function seriesNames(view: Pick<CompareView, "series" | "dataset">): string[] {
  const names = disambiguate(
    view.series.map((s) => nameParts(s, view.dataset).join(", ")),
    view.series.map((s) => s.started),
  );
  return names.map((n, i) => (view.series[i]!.n > 1 ? `${n} × ${view.series[i]!.n}` : n));
}

/** Names of the series for the sentence: without the parts they all share, so it says what
 * tells them apart. */
export function distinctNames(view: Pick<CompareView, "series" | "dataset">): string[] {
  const parts = view.series.map((s) => nameParts(s, view.dataset));
  const common =
    parts.length > 1 ? new Set(parts[0]!.filter((p) => parts.every((other) => other.includes(p)))) : new Set<string>();
  const names = disambiguate(
    parts.map((p) => {
      const kept = p.filter((x) => !common.has(x));
      return (kept.length ? kept : p).join(", ");
    }),
    view.series.map((s) => s.started),
  );
  return names.map((n, i) => (view.series[i]!.n > 1 ? `${n} × ${view.series[i]!.n}` : n));
}

/** Names of single runs (energy, speedup, per class): the model and what follows, with the date
 * when two runs would read the same. */
export function runNames(view: Pick<CompareView, "runs" | "dataset">): string[] {
  return disambiguate(
    view.runs.map((r) => nameParts(r, view.dataset).join(", ")),
    view.runs.map((r) => r.started),
  );
}

export interface Fragment {
  text: string;
  /** The text is the name of a series. */
  name: boolean;
}

/** The sentence of the comparison with each ``{sN}`` replaced by the name of series N. */
export function fillTemplate(template: string, names: string[]): Fragment[] {
  const out: Fragment[] = [];
  for (const [i, piece] of template.split(/\{s(\d+)\}/).entries()) {
    if (i % 2 === 0) {
      if (piece) out.push({ text: piece, name: false });
    } else {
      out.push({ text: names[Number(piece)] ?? "", name: true });
    }
  }
  return out;
}

// -- Differences against a reference ----------------------------------------------------------------

/** ``values`` minus the one at ``ref`` (a missing value stays missing). */
export function minusReference(values: (number | null)[], ref: number): (number | null)[] {
  const base = values[ref];
  return values.map((v) => (v == null || base == null ? null : v - base));
}

/** Index of the series that holds the run ``ref`` (the reference is chosen by run id so that it
 * survives averaging the seeds), or null. */
export function referenceIndex(view: Pick<CompareView, "series">, ref: string | null): number | null {
  if (!ref) return null;
  const i = view.series.findIndex((s) => s.run_ids.includes(ref));
  return i < 0 ? null : i;
}

/** Each curve minus the reference's value at the same epoch (the reference itself is left out).
 * An epoch the reference does not have gives no point. */
export function curvesMinusReference(set: CompareCurveSet, ref: number): CompareCurveSet {
  const base = new Map<number, number | null>();
  const reference = set.curves.find((c) => c.series === ref);
  reference?.epochs.forEach((e, i) => base.set(e, reference.mean[i] ?? null));
  return {
    ...set,
    curves: set.curves
      .filter((c) => c.series !== ref)
      .map((c) => ({
        ...c,
        std: null,
        n: null,
        mean: c.mean.map((v, i) => {
          const b = base.get(c.epochs[i]!);
          return v == null || b == null ? null : v - b;
        }),
      })),
  };
}

// -- CSV ------------------------------------------------------------------------------------------

function csvField(value: string | number | null | undefined): string {
  if (value == null) return "";
  const text = String(value);
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

/** RFC 4180 text of a table (every row ends in CRLF). */
export function toCsv(header: string[], rows: (string | number | null | undefined)[][]): string {
  return [header, ...rows].map((r) => r.map(csvField).join(",")).join("\r\n") + "\r\n";
}

/** Save ``text`` as a file in the browser (nothing leaves the page). */
export function downloadCsv(filename: string, header: string[], rows: (string | number | null | undefined)[][]): void {
  const url = URL.createObjectURL(new Blob([toCsv(header, rows)], { type: "text/csv;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// -- The table of final values ----------------------------------------------------------------------

const STATUS_TONE: Record<string, "ok" | "warn" | "error" | "info"> = {
  Finished: "ok",
  "Early stopped": "ok",
  Failed: "error",
  Interrupted: "warn",
  Stalled: "warn",
  Running: "info",
  // The server writes the state in the language of the request.
  Terminado: "ok",
  "Parada temprana": "ok",
  Fallido: "error",
  Interrumpido: "warn",
  "Sin actividad": "warn",
  "En curso": "info",
};

export function statusTone(label: string): "ok" | "warn" | "error" | "info" | "neutral" {
  return STATUS_TONE[label] ?? "neutral";
}

/** Columns of the table to show: never the ones nobody has a value for, and with ``hide`` not the
 * ones every series shares (the results always stay). */
export function visibleColumns(view: Pick<CompareView, "table">, hide: boolean): number[] {
  return view.table.columns.flatMap((c, i) => (c.empty || (hide && c.identical) ? [] : [i]));
}

/** The text of one cell: the run, model and dataset columns use the readable names. */
export function cellText(view: CompareView, names: string[], row: number, col: number): string {
  const key = view.table.columns[col]?.key;
  const raw = view.table.rows[row]?.[col] ?? "";
  if (key === "Run") return names[row] ?? raw;
  if (key === "Model") return view.series[row]?.model ? modelName(view.series[row]!.model) : raw;
  if (key === "Dataset") return datasetName(raw);
  return raw;
}

/** The whole table as header and rows (what "Download CSV" saves, hidden columns included). */
export function tableData(view: CompareView, names: string[]): { header: string[]; rows: string[][] } {
  const cols = view.table.columns.flatMap((c, i) => (c.empty ? [] : [i]));
  return {
    header: cols.map((i) => view.table.columns[i]!.label || view.table.columns[i]!.key),
    rows: view.table.rows.map((_, r) => cols.map((c) => cellText(view, names, r, c))),
  };
}
