// The Predictor page: what lives in the URL, how the numbers are written and which real runs have
// the configuration being asked about. Nothing here predicts anything: the API calculates (the
// formula is performance_model.py's) and the browser only chooses, formats and matches.
import type { PredictionView, PredictorOptions, PredictorParams, RunPredictionRow, RunRow } from "./api";
import { t as tr } from "../i18n";
import type { MessageKey } from "../i18n/en";
import { runHeading } from "./names";
import { fmtDate, fmtDuration, NO_VALUE } from "./utils";

export type ViewKey = "formulas" | "quality" | "scaling" | "benchmark" | "runs";

export const VIEWS: readonly { value: ViewKey; label: MessageKey }[] = [
  { value: "formulas", label: "pred.view.formulas" },
  { value: "quality", label: "pred.view.quality" },
  { value: "scaling", label: "pred.view.scaling" },
  { value: "benchmark", label: "pred.view.benchmark" },
  { value: "runs", label: "pred.view.runs" },
];

export function chosenView(raw: string | null): ViewKey {
  return VIEWS.find((v) => v.value === raw)?.value ?? "formulas";
}

type Kind = "text" | "int" | "float";
const KEYS: Record<keyof PredictorParams, Kind> = {
  model: "text",
  gpu: "text",
  strategy: "text",
  n_gpus: "int",
  micro_batches: "int",
  precision: "text",
  disk: "text",
  dataset: "text",
  train: "int",
  val: "int",
  batch: "int",
  epochs: "int",
  img_size: "int",
  in_chans: "int",
  num_classes: "int",
  rc: "float",
};
const PARAM_KEYS = Object.keys(KEYS) as (keyof PredictorParams)[];

/** What the address says: the parameters it names (the rest come from the form's defaults), the
 * view, the benchmark report and the GPU the real-runs table is limited to ("all" for none). */
export interface PredictorUrl {
  params: Partial<PredictorParams>;
  view: ViewKey;
  bench: string | null;
  on: string | null;
}

function numberOf(raw: string, kind: Kind): number | null {
  const n = Number(raw);
  if (raw.trim() === "" || !Number.isFinite(n)) return null;
  return kind === "int" ? (Number.isInteger(n) ? n : null) : n;
}

export function parsePredictor(search: URLSearchParams): PredictorUrl {
  const params: Record<string, string | number> = {};
  for (const key of PARAM_KEYS) {
    const raw = search.get(key);
    if (raw == null || raw === "") continue;
    if (KEYS[key] === "text") params[key] = raw;
    else {
      const n = numberOf(raw, KEYS[key]);
      if (n != null) params[key] = n;
    }
  }
  return { params: params as Partial<PredictorParams>, view: chosenView(search.get("view")), bench: search.get("bench"), on: search.get("on") };
}

/** The form with every field filled: the address first, then the defaults of the API. */
export function resolveParams(url: Partial<PredictorParams>, defaults: PredictorParams): PredictorParams {
  const merged = { ...defaults, ...url } as PredictorParams;
  return { ...merged, val: url.val ?? null, rc: url.rc ?? null, n_gpus: merged.strategy === "single" ? 1 : merged.n_gpus };
}

/** The address of a state: every parameter, so a copied link answers the same question. Other
 * parameters of the address (``theme``) stay. */
export function predictorSearch(params: PredictorParams, extra: { view?: ViewKey; bench?: string | null; on?: string | null }, prev?: URLSearchParams): string {
  const next = new URLSearchParams(prev);
  for (const key of PARAM_KEYS) {
    const v = params[key];
    if (v == null) next.delete(key);
    else next.set(key, String(v));
  }
  const set = (key: string, v: string | null | undefined) => (v ? next.set(key, v) : next.delete(key));
  if (extra.view !== undefined) set("view", extra.view === "formulas" ? null : extra.view);
  if (extra.bench !== undefined) set("bench", extra.bench);
  if (extra.on !== undefined) set("on", extra.on);
  const text = next.toString();
  return text ? `?${text}` : "";
}

/** The link "Predict this configuration" of a run. */
export function predictorHref(params: PredictorParams): string {
  return `/predictor${predictorSearch(params, {})}`;
}

/** A preset sets the split sizes; "custom" leaves the numbers as they are. */
export function applyDataset(params: PredictorParams, id: string, options: PredictorOptions): PredictorParams {
  const preset = options.datasets.find((d) => d.id === id);
  if (!preset) return { ...params, dataset: id };
  return { ...params, dataset: id, train: preset.train, val: preset.val ?? null, in_chans: preset.in_chans, num_classes: preset.num_classes };
}

// -- Numbers -------------------------------------------------------------------------------------

export const fmtGb = (gb: number): string => `${gb.toFixed(1)} GB`;

const LIMIT: Record<string, MessageKey> = { compute: "pred.limit.compute", io: "pred.limit.io", sync: "pred.limit.sync" };

/** What limits an epoch (compute, io, sync) in the language of the page; another word passes through. */
export function limitName(word: string): string {
  const key = LIMIT[word];
  return key ? tr(key) : word;
}

/** 'compute-bound' ('limitado por cómputo'). */
export const boundText = (word: string): string => tr("pred.bound", { limit: limitName(word) });

/** '63 Wh' below a kilowatt-hour, '1.25 kWh' above. */
export function fmtWh(wh: number): string {
  if (wh >= 1000) return `${(wh / 1000).toFixed(2)} kWh`;
  return wh >= 100 ? `${Math.round(wh)} Wh` : `${wh.toFixed(1)} Wh`;
}

/** Signed percent error: '+12 %' when the prediction is above what was measured. */
export function fmtError(pct: number | null | undefined): string {
  if (pct == null) return NO_VALUE;
  const r = Math.round(pct);
  return `${r > 0 ? "+" : r < 0 ? "-" : ""}${Math.abs(r)} %`;
}

export const fmtPct = (pct: number): string => `${Math.round(pct)} %`;
export const fmtShare = (share: number): string => `${Math.round(share * 100)} %`;

/** Seconds as a duration with the unit that reads best ('100 s', '3.2 min', '1 h 05 min'). */
export function fmtSpan(seconds: number): string {
  if (seconds < 90) return `${Math.round(seconds)} s`;
  if (seconds < 5400) return `${(seconds / 60).toFixed(1)} min`;
  return fmtDuration(seconds);
}

// -- Against real runs ---------------------------------------------------------------------------

/** The strategy name the Runs table uses for a strategy of the predictor. */
const MODE_OF: Record<string, string> = { heterogeneous: "ddp_hetero" };
const DATA_PARALLEL = ["ddp", "heterogeneous"];
const baseModel = (name: string): string => name.split(".")[0] ?? name;

/** Runs whose recorded setup is the configuration of the form: same model, GPU, strategy and GPU
 * count, precision, resolution and per-GPU batch. Newest first. */
export function matchingRuns(rows: RunRow[], preds: RunPredictionRow[], p: PredictorParams): RunRow[] {
  const byId = new Map(rows.map((r) => [r.id, r]));
  const perGpu = DATA_PARALLEL.includes(p.strategy) ? Math.max(1, Math.floor(p.batch / p.n_gpus)) : p.batch;
  return preds
    .filter((x) => {
      const r = byId.get(x.run_id);
      return (
        r != null &&
        baseModel(r.model) === baseModel(p.model) &&
        r.mode === (MODE_OF[p.strategy] ?? p.strategy) &&
        (r.precision || "fp32") === p.precision &&
        x.gpu === p.gpu &&
        x.n_gpus === p.n_gpus &&
        x.img_size === p.img_size &&
        x.batch_per_gpu === perGpu
      );
    })
    .flatMap((x) => byId.get(x.run_id) ?? [])
    .sort((a, b) => b.started_at.localeCompare(a.started_at));
}

export interface ErrorSummary {
  n: number;
  /** Median of the absolute error, in percent. */
  median: number;
  /** Share (0 to 1) of the runs within 20 % of what they measured. */
  within: number;
  /** Mean signed error: positive when the predictor is slower than the runs. */
  bias: number;
}

export function errorSummary(rows: RunPredictionRow[]): ErrorSummary | null {
  const errs = rows.flatMap((r) => (r.error_pct == null ? [] : [r.error_pct]));
  if (!errs.length) return null;
  const abs = errs.map(Math.abs).sort((a, b) => a - b);
  const mid = Math.floor(abs.length / 2);
  const median = abs.length % 2 ? abs[mid]! : (abs[mid - 1]! + abs[mid]!) / 2;
  return {
    n: errs.length,
    median,
    within: abs.filter((e) => e <= 20).length / abs.length,
    bias: errs.reduce((a, b) => a + b, 0) / errs.length,
  };
}

/** The GPU the real-runs table starts on: the form's, when some run measured on it. */
export function defaultOn(preds: RunPredictionRow[], gpu: string): string {
  return preds.some((r) => r.gpu === gpu && r.error_pct != null) ? gpu : "all";
}

export function gpusWithRuns(preds: RunPredictionRow[]): string[] {
  return [...new Set(preds.flatMap((r) => (r.gpu && r.error_pct != null ? [r.gpu] : [])))].sort();
}

/** The rows of the table: the chosen GPU (or all), those with an error first, largest error first. */
export function runsOfGpu(preds: RunPredictionRow[], on: string): RunPredictionRow[] {
  return preds
    .filter((r) => on === "all" || r.gpu === on)
    .sort((a, b) => {
      if ((a.error_pct == null) !== (b.error_pct == null)) return a.error_pct == null ? 1 : -1;
      return Math.abs(b.error_pct ?? 0) - Math.abs(a.error_pct ?? 0);
    });
}

/** A run in a table of the page: what it trained, how and when ('ViT-S/16 on PANDA, ddp, amp, 29 Nov 10:00'). */
export function runLabel(r: RunRow): string {
  const how = [r.mode, r.precision].filter(Boolean).join(", ");
  return `${runHeading(r.model, r.dataset)}, ${how ? `${how}, ` : ""}${fmtDate(r.started_at)}`;
}

export const KIND_SHORT: Record<string, MessageKey> = {
  "calibration (in-sample)": "pred.kind.calibration",
  "validation (out-of-sample)": "pred.kind.validation",
};

// -- Sentences ---------------------------------------------------------------------------------

/** The answer in one sentence, from the numbers the API returned (nothing is recomputed). */
export function leadSentence(v: PredictionView, modelLabel: string): string {
  const { params: p, answer: a } = v;
  const where = p.n_gpus > 1 ? `${p.n_gpus} x ${p.gpu}` : p.gpu;
  const how = p.strategy === "single" ? "" : `, ${p.strategy.replace("_", " ")}`;
  const noFit =
    a.gpu_vram_gb != null
      ? tr("pred.lead.noFitGpu", { vram: fmtGb(a.vram_gb), gb: a.gpu_vram_gb.toFixed(0) })
      : tr("pred.lead.noFit", { vram: fmtGb(a.vram_gb) });
  const line = tr("pred.lead.line", {
    model: modelLabel,
    where,
    how,
    epoch: fmtSpan(a.epoch_s),
    epochs: a.epochs,
    total: fmtSpan(a.total_s),
    vram: fmtGb(a.vram_gb),
    energy: fmtWh(a.energy_total_wh),
  });
  return a.fits ? line : `${noFit} ${line}`;
}

/** How far to trust the answer on this GPU, from the real runs checked so far. */
export function trustLine(t: PredictionView["trust"]): string {
  const base =
    t.median_abs_pct == null
      ? t.sentence
      : tr(t.n_runs === 1 ? "pred.trust.one" : "pred.trust.many", { gpu: t.gpu, pct: fmtPct(t.median_abs_pct), n: t.n_runs });
  return t.median_abs_pct != null && t.running ? tr("pred.trust.still", { base, done: t.done, total: t.total }) : base;
}
