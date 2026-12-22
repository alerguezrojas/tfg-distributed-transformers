// "Expected and measured" of a run: how each quantity is written, the bars of the epoch and the
// sentence that sums it up. The values and their errors come from the API.
import { t as tr } from "../i18n";
import type { MessageKey } from "../i18n/en";
import type { RunCheckRow, RunCheckView } from "./api";
import { fmtGb, fmtSpan, fmtWh } from "./predictor";
import { fmtMetric } from "./utils";

const LABEL: Record<string, MessageKey> = {
  epoch: "check.row.epoch",
  train: "check.row.train",
  eval: "check.row.eval",
  img_s: "check.row.img_s",
  vram: "check.row.vram",
  energy: "check.row.energy",
  f1: "check.row.f1",
};

export function checkLabel(key: string): string {
  const label = LABEL[key];
  return label ? tr(label) : key;
}

export function fmtCheck(key: string, value: number): string {
  if (key === "img_s") return `${Math.round(value)} img/s`;
  if (key === "vram") return fmtGb(value);
  if (key === "energy") return fmtWh(value);
  if (key === "f1") return fmtMetric(value);
  // The validation of a small dataset lasts a couple of seconds: rounded, its error would not show.
  return value < 10 ? `${value.toFixed(1)} s` : fmtSpan(value);
}

export interface CheckBar {
  key: "predicted" | "benchmark" | "measured";
  text: string;
  /** Length against the longest of the three, 0 to 1. */
  share: number;
}

const epochOf = (v: RunCheckView): RunCheckRow | undefined => v.rows.find((r) => r.key === "epoch");

/** The epoch time of the three sources, as bars of one scale. */
export function checkBars(v: RunCheckView): CheckBar[] {
  const row = epochOf(v);
  if (!row) return [];
  const found = (["predicted", "benchmark", "measured"] as const).flatMap((key) => (row[key] != null ? [{ key, value: row[key] }] : []));
  const longest = Math.max(...found.map((f) => f.value));
  return found.map((f) => ({ key: f.key, text: fmtCheck("epoch", f.value), share: longest > 0 ? f.value / longest : 0 }));
}

/** "an epoch took 210 s; the prediction was 1 % over and the benchmark 13 % under". */
export function checkSummary(v: RunCheckView): string {
  const row = epochOf(v);
  if (!row) return tr("check.sum.noEpoch");
  const time = fmtCheck("epoch", row.measured);
  const off = (pct: number) => {
    const n = Math.abs(Math.round(pct));
    return n === 0 ? tr("check.sum.exact") : tr(pct > 0 ? "check.sum.over" : "check.sum.under", { n });
  };
  const p = row.predicted_error_pct;
  const b = row.benchmark_error_pct;
  if (p != null && b != null) return tr("check.sum.both", { time, p: off(p), b: off(b) });
  if (p != null) return tr("check.sum.predicted", { time, p: off(p) });
  if (b != null) return tr("check.sum.benchmark", { time, b: off(b) });
  return tr("check.sum.noEpoch");
}
