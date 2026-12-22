// The figures of the Overview band: which ones a run gets (by task and by what its files have)
// and how each one reads against the first epoch. Pure; every number comes from the API.
import type { ClassReport, MetricSeries, RunDetail } from "./api";
import { t } from "../i18n";
import { fmtMetric } from "./utils";

export interface KpiSpec {
  label: string;
  value: string;
  /** Change since the first epoch; ``good`` is false when the figure got worse. */
  delta?: { text: string; reference: string; good: boolean };
  /** The same change as its two ends: the first epoch and the one the value is of. */
  from?: { epoch: number; value: string; at: number };
  /** Shown instead of the delta when there is nothing to compare with. */
  note?: string;
}

/** '+0.132' / '-0.020': the change of a [0, 1] metric, three decimals, always signed. */
export function fmtDelta(d: number): string {
  return `${d < 0 ? "-" : "+"}${Math.abs(d).toFixed(3)}`;
}

/** '90.3%': a share with one decimal. */
export function fmtPercent(share: number): string {
  return `${(share * 100).toFixed(1)}%`;
}

/** '+15.1 pts': the change of a share, in percentage points. */
export function fmtPoints(d: number): string {
  return `${d < 0 ? "-" : "+"}${Math.abs(d * 100).toFixed(1)} ${t("kpi.points")}`;
}

/** Value of ``values`` (one per curve point) at ``epoch``, and the first one that is known. */
function pick(detail: RunDetail, values: (number | null)[], epoch: number | null | undefined) {
  const at = detail.curves.findIndex((c) => c.epoch === epoch);
  const firstAt = values.findIndex((v) => v != null);
  const value = at >= 0 ? (values[at] ?? null) : null;
  return {
    value: value ?? null,
    first: firstAt >= 0 ? (values[firstAt] ?? null) : null,
    firstEpoch: detail.curves[firstAt]?.epoch ?? null,
  };
}

function metricKpi(detail: RunDetail, label: string, values: (number | null)[]): KpiSpec | null {
  const best = detail.verdict.best_epoch;
  const { value, first, firstEpoch } = pick(detail, values, best);
  if (value == null) return null;
  if (first == null || firstEpoch == null || best == null || best <= firstEpoch) {
    return { label, value: fmtMetric(value), note: best != null ? t("kpi.atEpoch", { epoch: best }) : undefined };
  }
  const d = value - first;
  return {
    label,
    value: fmtMetric(value),
    delta: { text: fmtDelta(d), reference: t("kpi.since", { epoch: firstEpoch, value: fmtMetric(first) }), good: d >= 0 },
    from: { epoch: firstEpoch, value: fmtMetric(first), at: best },
  };
}

function shareKpi(label: string, value: number | null, first: number | null, firstEpoch: number | null, epoch: number | null): KpiSpec | null {
  if (value == null) return null;
  if (first == null || firstEpoch == null || epoch == null || epoch <= firstEpoch) {
    return { label, value: fmtPercent(value) };
  }
  const d = value - first;
  return {
    label,
    value: fmtPercent(value),
    delta: { text: fmtPoints(d), reference: t("kpi.since", { epoch: firstEpoch, value: fmtPercent(first) }), good: d >= 0 },
    from: { epoch: firstEpoch, value: fmtPercent(first), at: epoch },
  };
}

const seriesOf = (detail: RunDetail, key: string): MetricSeries | undefined => detail.val_metrics.find((m) => m.key === key);

/** The AUC series when it exists and is not already the main metric. */
export function extraAuc(detail: RunDetail): MetricSeries | undefined {
  const auc = seriesOf(detail, "val_auc");
  if (!auc) return undefined;
  const isMain = detail.metric_name.toLowerCase() === "auc" || detail.val_metrics[0]?.key === "val_auc";
  return isMain ? undefined : auc;
}

/** Figures in the band at most: the strip is four cells wide. */
export const MAX_KPIS = 4;

/** The band under the header: the main metric at the best epoch; for ordered classes the share
 * within one grade and the exact one (from the full-validation report); otherwise Accuracy; and
 * AUC when it is not the main one. Each carries its change since the first epoch. */
/** The run's task is multi-label (the "Task" setting the API builds from the run metadata). */
export function isMultilabel(detail: RunDetail): boolean {
  const task = detail.settings.find((s) => s.name === "Task")?.value ?? "";
  return task.startsWith("multilabel");
}

export function kpiBand(detail: RunDetail, report: ClassReport | null | undefined): KpiSpec[] {
  const out: (KpiSpec | null)[] = [
    metricKpi(
      detail,
      t("kpi.validation", { metric: detail.metric_name }),
      detail.curves.map((c) => c.val_metric ?? null),
    ),
  ];
  if (report?.available && report.ordinal) {
    const first = report.first;
    const where = report.epoch !== detail.verdict.best_epoch && report.epoch != null ? t("kpi.where", { epoch: report.epoch }) : "";
    out.push(shareKpi(t("kpi.withinOne", { where }), report.within_one ?? null, first?.within_one ?? null, first?.epoch ?? null, report.epoch ?? null));
    out.push(shareKpi(t("kpi.exact", { where }), report.exact ?? null, first?.exact ?? null, first?.epoch ?? null, report.epoch ?? null));
  } else if (!isMultilabel(detail)) {
    // Multi-label accuracy is the mean over labels, inflated by the many negatives: left out.
    const acc = seriesOf(detail, "val_acc");
    if (acc && detail.val_metrics[0]?.key !== "val_acc") out.push(metricKpi(detail, acc.label, acc.values));
  }
  const auc = extraAuc(detail);
  if (auc) out.push(metricKpi(detail, auc.label, auc.values));
  const band = out.filter((k): k is KpiSpec => k != null);
  // A run with few metrics fills the band from the rest of its table (Precision, Recall...),
  // never repeating the main one (the first series) or a figure already there.
  const shown = new Set(band.map((k) => k.label));
  for (const s of detail.val_metrics.slice(1)) {
    if (band.length >= MAX_KPIS) break;
    if (shown.has(s.label) || s.label === detail.metric_name) continue;
    if (s.key === "val_acc" && isMultilabel(detail)) continue;
    const extra = metricKpi(detail, s.label, s.values);
    if (extra) band.push(extra);
  }
  return band;
}
