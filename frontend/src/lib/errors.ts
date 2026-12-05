// Logic of the Errors tab: which views and sources there are, what a cell of the confusion matrix
// says, how intervals and metrics are written and the tables behind each chart. Pure: every number
// comes from the API (computed in Python by src/analysis); here they are only chosen and formatted.
import type { TableData } from "../components/ValueTable";
import type {
  CalibrationResult,
  ConfusionResult,
  CurvesResult,
  ErrorView,
  ErrorsOverview,
  Interval,
  OperatingResult,
  PerClassResult,
  SubgroupResult,
} from "./errorsApi";
import { NO_VALUE } from "./utils";

export type ViewKey = "confusion" | "per-class" | "curves" | "calibration" | "operating" | "subgroups" | "misclassified" | "samples";

/** Short names of the segmented control; the server sends the same keys with its own labels. */
export const VIEW_LABELS: Record<ViewKey, string> = {
  confusion: "Confusion",
  "per-class": "Per class",
  curves: "ROC and PR",
  calibration: "Calibration",
  operating: "Operating point",
  subgroups: "Subgroups",
  misclassified: "Misclassified",
  samples: "Samples",
};

const ORDER = Object.keys(VIEW_LABELS) as ViewKey[];

/** The views with data first, each group in its own order (the ones without go to the end). */
export function orderedViews(views: ErrorView[]): ErrorView[] {
  const known = views.filter((v) => ORDER.includes(v.key as ViewKey));
  const rank = (v: ErrorView) => ORDER.indexOf(v.key as ViewKey);
  const byOrder = (a: ErrorView, b: ErrorView) => rank(a) - rank(b);
  return [...known.filter((v) => v.available).sort(byOrder), ...known.filter((v) => !v.available).sort(byOrder)];
}

/** The view to show: the wanted one if it exists, else the first with data. */
export function chosenView(wanted: string | null, ordered: ErrorView[]): ErrorView | undefined {
  return ordered.find((v) => v.key === wanted) ?? ordered[0];
}

/** '14' to 'Epoch 14, the best one'. */
export function epochLabel(epoch: number, best: number | null | undefined): string {
  return epoch === best ? `Epoch ${epoch}, the best` : `Epoch ${epoch}`;
}

/** The URL's number if it is a whole one, else null (a bad ``?epoch=`` falls back to the best). */
export function intParam(text: string | null): number | null {
  if (text == null || !/^\d+$/.test(text)) return null;
  return Number(text);
}

/** The URL's decimal in (0, 1), else null. */
export function thresholdParam(text: string | null): number | null {
  if (text == null) return null;
  const v = Number(text);
  return Number.isFinite(v) && v > 0 && v < 1 ? v : null;
}

/** Where a threshold slider starts: the recorded one to two decimals, kept in 0.05-0.95 (the same
 * rule as the server, which uses it when no threshold is asked for). */
export function defaultThreshold(recorded: number | null | undefined): number {
  const v = recorded == null ? 0.5 : Math.round(recorded * 100) / 100;
  return Math.min(Math.max(v, 0.05), 0.95);
}

// -- Numbers -----------------------------------------------------------------------------------

export const f3 = (v: number | null | undefined): string => (v == null ? NO_VALUE : v.toFixed(3));
export const f4 = (v: number | null | undefined): string => (v == null ? NO_VALUE : v.toFixed(4));
export const f2 = (v: number | null | undefined): string => (v == null ? NO_VALUE : v.toFixed(2));
export const withSign2 = (v: number | null | undefined): string => (v == null ? NO_VALUE : `${v > 0 ? "+" : ""}${v.toFixed(2)}`);

export function fmtCount(n: number | null | undefined): string {
  return n == null ? "-" : n.toLocaleString("en-US");
}

/** A count that fits a matrix cell: '43,884' becomes '43.9k' from 10,000 up. */
export function compactCount(n: number): string {
  if (n < 10_000) return String(n);
  if (n < 1_000_000) return `${(n / 1000).toFixed(n < 100_000 ? 1 : 0)}k`;
  return `${(n / 1_000_000).toFixed(1)}M`;
}

/** '0.912 [0.887, 0.934]'; the estimate alone without an interval; '-' when it is undefined. */
export function intervalText(i: Interval | null | undefined, digits = 3): string {
  if (!i || i.estimate == null) return NO_VALUE;
  const est = i.estimate.toFixed(digits);
  return i.lo == null || i.hi == null ? est : `${est} [${i.lo.toFixed(digits)}, ${i.hi.toFixed(digits)}]`;
}

/** Only the bracket: '[0.887, 0.934]', or null without an interval. */
export function bracketText(i: Interval | null | undefined, digits = 3): string | null {
  return !i || i.lo == null || i.hi == null ? null : `[${i.lo.toFixed(digits)}, ${i.hi.toFixed(digits)}]`;
}

/** The bootstrap choices of the interval selector, 0 meaning off. */
export const BOOT_CHOICES = [0, 200, 1000, 2000] as const;

/** Resamples to start with: 200, but none when the data are large (a bootstrap of the 120,000
 * test samples of BigEarthNet takes about twenty seconds). */
export function defaultBoot(n: number, classes: number): number {
  return n * Math.max(classes, 1) > 1_000_000 ? 0 : 200;
}

/** Warning under the interval selector when the data are large enough to make it slow. */
export function bootCost(n: number, classes: number, boot: number): string | null {
  if (boot === 0 || n * Math.max(classes, 1) <= 1_000_000) return null;
  const seconds = Math.round((boot / 200) * (n * Math.max(classes, 1)) / 110_000);
  return `With ${fmtCount(n)} samples this takes about ${seconds} seconds the first time.`;
}

// -- Confusion matrix --------------------------------------------------------------------------

/** Samples in each row: the true class. In a multi-label task a sample is in every row of its labels,
 * so the row is the class's positives (true positives plus false negatives). */
export function rowTotals(r: Pick<ConfusionResult, "kind" | "matrix" | "per_class">): number[] {
  if (r.kind === "multilabel") return r.per_class.map((c) => c.tp + c.fn);
  return r.matrix.map((row) => row.reduce((s, x) => s + x, 0));
}

export type MatrixMode = "counts" | "share";

/** What a cell writes: the count, or its share of the row (empty rows read as 0). */
export function cellText(mode: MatrixMode, n: number, total: number): string {
  if (n === 0) return "0";
  if (mode === "counts") return compactCount(n);
  const share = total > 0 ? (100 * n) / total : 0;
  return share < 1 ? "<1%" : `${Math.round(share)}%`;
}

/** A cell of a matrix read from the training CSV, which stores shares of the true class (0 to 1)
 * and no counts: the value itself, as a percentage. */
export function shareText(v: number): string {
  if (v === 0) return "0";
  const pct = 100 * v;
  return pct < 1 ? "<1%" : `${Math.round(pct)}%`;
}

/** Tooltip of a cell: 'True ISUP 3, predicted ISUP 2: 17 of 85 (20.0%)'. */
export function cellTitle(r: Pick<ConfusionResult, "classes" | "kind">, i: number, j: number, n: number, total: number): string {
  const pct = total > 0 ? ((100 * n) / total).toFixed(1) : "0.0";
  return `${r.kind === "multilabel" ? "Labelled" : "True"} ${r.classes[i]}, predicted ${r.classes[j]}: ${fmtCount(n)} of ${fmtCount(total)} (${pct}%)`;
}

/** The sentence over the list of samples of a cell. */
export function cellSentence(r: Pick<ConfusionResult, "classes" | "kind">, i: number, j: number, total: number, shown: number): string {
  const same = i === j;
  const a = r.classes[i];
  const b = r.classes[j];
  const what =
    r.kind === "multilabel"
      ? same
        ? `${a}: labelled and predicted`
        : `Labelled ${a}, also predicted ${b}`
      : same
        ? `${a}: right answers`
        : `${a} predicted as ${b}`;
  const count = `${fmtCount(total)} ${total === 1 ? "sample" : "samples"}`;
  return shown < total ? `${what}, ${count} (showing ${shown})` : `${what}, ${count}`;
}

export function confusionTable(r: ConfusionResult): TableData {
  return { header: ["True \\ predicted", ...r.classes], rows: r.matrix.map((row, i) => [r.classes[i] ?? String(i), ...row.map((v) => (r.origin === "csv" ? (100 * v).toFixed(1) + "%" : String(v)))]) };
}

export function countsTable(r: ConfusionResult): TableData {
  return {
    header: ["Class", "True positive", "False positive", "False negative", "True negative"],
    rows: r.per_class.map((c) => [c.name, String(c.tp), String(c.fp), String(c.fn), String(c.tn)]),
  };
}

// -- Per class ---------------------------------------------------------------------------------

export type ClassSort = "weakest" | "name" | "support";

/** Rows of the per-class table in the order asked: weakest F1 first (the default: what to fix),
 * by name, or by support. Undefined scores go last. */
export function sortClasses<T extends { name: string; support: number | null; f1?: number | null }>(rows: T[], by: ClassSort): T[] {
  const copy = [...rows];
  if (by === "name") return copy.sort((a, b) => a.name.localeCompare(b.name));
  if (by === "support") return copy.sort((a, b) => (b.support ?? -1) - (a.support ?? -1));
  return copy.sort((a, b) => (a.f1 ?? Infinity) - (b.f1 ?? Infinity));
}

/** The ``k`` classes with the lowest F1 (the trend chart starts with them), in the data's order. */
export function weakestClasses(rows: { name: string; f1?: number | null }[], k: number): string[] {
  const picked = new Set(
    [...rows].sort((a, b) => (a.f1 ?? Infinity) - (b.f1 ?? Infinity)).slice(0, k).map((r) => r.name),
  );
  return rows.filter((r) => picked.has(r.name)).map((r) => r.name);
}

/** The first ``k`` names (the ROC chart starts with five classes: drawing 19 is unreadable). */
export const firstClasses = (names: string[], k: number): string[] => names.slice(0, k);

export function perClassTable(r: PerClassResult): TableData {
  return {
    header: ["Class", "Support", "Precision", "Recall", "F1"],
    rows: r.classes.map((c) => [c.name, fmtCount(c.support), f3(c.precision), f3(c.recall), f3(c.f1)]),
  };
}

export type TrendMetric = "f1" | "precision" | "recall";
export const TREND_LABELS: Record<TrendMetric, string> = { f1: "F1", precision: "Precision", recall: "Recall" };

export function trendTable(r: PerClassResult, metric: TrendMetric, names: string[]): TableData {
  const lines = r.trend.filter((l) => names.includes(l.name));
  return {
    header: ["Epoch", ...lines.map((l) => l.name)],
    rows: r.trend_epochs.map((e, i) => [String(e), ...lines.map((l) => f3(l[metric][i]))]),
  };
}

// -- Curves, calibration, operating point, subgroups ------------------------------------------

export function curvesTable(r: CurvesResult): TableData {
  const cell = (c: CurvesResult["table"][number], key: string, v: number | null | undefined) =>
    c.ci?.[key] ? intervalText(c.ci[key]) : f3(v);
  return {
    header: ["Class", "Support", "AUC", "AP", "F1", "Sensitivity", "Specificity", "Precision"],
    rows: r.table.map((c) => [
      c.name,
      String(c.support),
      cell(c, "auc", c.auc),
      cell(c, "ap", c.ap),
      cell(c, "f1", c.f1),
      cell(c, "sensitivity", c.sensitivity),
      cell(c, "specificity", c.specificity),
      f3(c.precision),
    ]),
  };
}

export const MACRO_LABELS: Record<string, string> = {
  auc: "Macro AUC",
  ap: "Macro AP",
  f1: "Macro F1",
  sensitivity: "Sensitivity",
  specificity: "Specificity",
  accuracy: "Accuracy",
};

export function sweepTable(r: CurvesResult): TableData {
  const s = r.sweep;
  if (!s) return { header: ["Threshold"], rows: [] };
  return {
    header: ["Threshold", "F1 (macro)", "Precision", "Sensitivity", "Specificity"],
    rows: s.thresholds.map((t, i) => [t.toFixed(2), f3(s.f1[i]), f3(s.precision[i]), f3(s.sensitivity[i]), f3(s.specificity[i])]),
  };
}

export function rocTable(r: CurvesResult, kind: "roc" | "pr", names: string[]): TableData {
  const lines = (r.classes ?? []).filter((c) => names.includes(c.name));
  const head = kind === "roc" ? ["Class", "False positive rate", "True positive rate"] : ["Class", "Recall", "Precision"];
  return { header: head, rows: lines.flatMap((c) => c[kind].x.map((x, i) => [c.name, f3(x), f3(c[kind].y[i])])) };
}

export function calibrationTable(r: CalibrationResult): TableData {
  return {
    header: ["Confidence bin", "Predictions", "Mean confidence", "Accuracy"],
    rows: r.bins.map((b) => [`${b.lower.toFixed(2)} to ${b.upper.toFixed(2)}`, String(b.count), f3(b.confidence), f3(b.accuracy)]),
  };
}

export function calibrationClassTable(r: CalibrationResult): TableData {
  return {
    header: ["Class", "Positives", "ECE", "MCE", "Brier", "Adaptive ECE", "Slope", "Intercept"],
    rows: r.classes.map((c) => [c.name, String(c.positives), f4(c.ece), f4(c.mce), f4(c.brier), f4(c.ace), f2(c.slope), withSign2(c.intercept)]),
  };
}

export function evolutionTable(ev: { epochs: number[]; series: Record<string, (number | null)[]> }, digits = 4): TableData {
  const names = Object.keys(ev.series);
  return {
    header: ["Epoch", ...names],
    rows: ev.epochs.map((e, i) => [String(e), ...names.map((n) => (ev.series[n]?.[i] == null ? NO_VALUE : (ev.series[n]?.[i] as number).toFixed(digits)))]),
  };
}

export const POINT_LABELS: Record<string, string> = {
  sensitivity: "Sensitivity",
  specificity: "Specificity",
  ppv: "PPV",
  npv: "NPV",
  f1: "F1",
  accuracy: "Accuracy",
};

/** One plain sentence for each predictive-value figure (the glossary under the figures). */
export const POINT_HELP: Record<string, string> = {
  sensitivity: "Of the real positives, the share the model catches (recall).",
  specificity: "Of the real negatives, the share it clears.",
  ppv: "Of those called positive, the share that really are. It depends on how common the condition is.",
  npv: "Of those called negative, the share that really are. It depends on how common the condition is.",
  f1: "The balance of precision and sensitivity.",
  accuracy: "The share of calls that are right.",
};

/** The 2x2 table of an operating point: rows are the real class, columns the call. */
export function twoByTwo(counts: Record<string, number>): TableData {
  return {
    header: ["", "Called positive", "Called negative"],
    rows: [
      ["Really positive", String(counts.tp ?? 0), String(counts.fn ?? 0)],
      ["Really negative", String(counts.fp ?? 0), String(counts.tn ?? 0)],
    ],
  };
}

export function operatingTable(r: OperatingResult): TableData {
  return {
    header: ["Metric", "Value", "Lower", "Upper"],
    rows: Object.entries(r.metrics).map(([k, v]) => [POINT_LABELS[k] ?? k, f3(v.estimate), f3(v.lo), f3(v.hi)]),
  };
}

export function cutoffTable(r: OperatingResult): TableData {
  return {
    header: ["Cut-off", "Positives", "Negatives", "Sensitivity", "Specificity", "PPV", "NPV", "AUC"],
    rows: r.cutoffs.map((c) => [c.label, String(c.n_pos), String(c.n_neg), f3(c.sensitivity), f3(c.specificity), f3(c.ppv), f3(c.npv), f3(c.auc)]),
  };
}

export const SUBGROUP_METRICS = ["auc", "f1", "sensitivity", "specificity", "ece"] as const;
export type SubgroupMetric = (typeof SUBGROUP_METRICS)[number];
export const SUBGROUP_LABELS: Record<SubgroupMetric, string> = { auc: "AUC", f1: "F1", sensitivity: "Sensitivity", specificity: "Specificity", ece: "ECE" };

/** A group's metric with its interval: '0.842 [0.811, 0.877]'. */
export function groupCell(g: SubgroupResult["groups"][number], m: SubgroupMetric): string {
  const v = g.metrics[m];
  const ci = g.ci?.[m];
  if (v == null) return NO_VALUE;
  return ci && ci[0] != null && ci[1] != null ? `${v.toFixed(3)} [${ci[0].toFixed(3)}, ${ci[1].toFixed(3)}]` : v.toFixed(3);
}

export function groupTable(r: SubgroupResult): TableData {
  const rows = [...(r.overall ? [r.overall] : []), ...r.groups];
  return {
    header: ["Group", "Samples", ...SUBGROUP_METRICS.map((m) => SUBGROUP_LABELS[m])],
    rows: rows.map((g) => [g.group, g.small ? `${g.n} (small)` : String(g.n), ...SUBGROUP_METRICS.map((m) => groupCell(g, m))]),
  };
}

export function gapTable(r: SubgroupResult): TableData {
  return {
    header: ["Metric", "Gap", "Highest group", "Highest", "Lowest group", "Lowest"],
    rows: r.gaps.map((g) => [g.metric, f3(g.gap), g.high_group ?? NO_VALUE, f3(g.high), g.low_group ?? NO_VALUE, f3(g.low)]),
  };
}

/** The sentence over the gap table: the metric with the widest gap, or why there is none. */
export function gapSentence(r: SubgroupResult): string {
  const known = r.gaps.filter((g) => g.gap != null);
  if (known.length === 0) return `Needs at least two groups of ${r.min_size} samples or more.`;
  const widest = known.reduce((a, b) => ((b.gap ?? 0) > (a.gap ?? 0) ? b : a));
  return `The widest gap is in ${widest.metric}: ${f3(widest.gap)} between ${widest.high_group} and ${widest.low_group}. It is a difference of two estimates: compare it with their intervals.`;
}

// -- Samples -----------------------------------------------------------------------------------

/** 'ISUP 4 0.62, ISUP 3 0.31': the highest probabilities of a sample. */
export function topText(top: { name: string; prob: number }[], k = 3): string {
  return top
    .slice(0, k)
    .map((t) => `${t.name} ${t.prob >= 0.995 ? "1.00" : t.prob < 0.005 ? "<0.01" : t.prob.toFixed(2)}`)
    .join(", ");
}

/** Accessible name of a sample's picture. */
export function sampleAlt(r: { pos: number; true: string; pred: string; correct: boolean }): string {
  return `Sample ${r.pos}, true ${r.true}, predicted ${r.pred}, ${r.correct ? "right" : "wrong"}`;
}

export const SORT_LABELS = {
  position: "Position",
  loss_desc: "Loss, highest first",
  loss_asc: "Loss, lowest first",
  confidence_desc: "Confidence, highest first",
  confidence_asc: "Confidence, lowest first",
} as const;

export const OUTCOME_LABELS = { all: "All", correct: "Right", wrong: "Wrong" } as const;
export const FLIP_LABELS = { all: "All", changed: "Changed", to_wrong: "Now wrong", to_right: "Now right" } as const;

/** 'Page 2 of 5' arithmetic: the page count and the offset of a page (1-based). */
export function pageCount(total: number, size: number): number {
  return Math.max(1, Math.ceil(total / size));
}

/** The overview with what the tab needs to ask for: true when the page can show the view at all. */
export function canShow(ov: ErrorsOverview | undefined): ov is ErrorsOverview {
  return !!ov && ov.available;
}
