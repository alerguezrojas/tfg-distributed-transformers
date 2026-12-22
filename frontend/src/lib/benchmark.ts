// The form that measures this machine: what is typed for the batch sizes, and how far a benchmark is.
import { t } from "../i18n";
import type { BenchmarkJob } from "./api";

export const MAX_SIZES = 8;
const MAX_BATCH = 4096;

/** '16, 32 64' as numbers in order and without repeats, or ``null`` if something is not a batch size. */
export function parseSizes(text: string): number[] | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean);
  const sizes = [...new Set(parts.map(Number))].sort((a, b) => a - b);
  const ok = sizes.length > 0 && sizes.length <= MAX_SIZES && sizes.every((n) => Number.isInteger(n) && n >= 1 && n <= MAX_BATCH);
  return ok && parts.every((p) => /^\d+$/.test(p)) ? sizes : null;
}

/** Share done (0-1): the model loads before the first size and the report is written after the last. */
export const benchProgress = (j: Pick<BenchmarkJob, "step" | "steps">): number => (j.steps ? j.step / (j.steps + 1) : 0);

export function benchStep(j: Pick<BenchmarkJob, "step" | "steps" | "batch">): string {
  return j.step ? t("bench.step", { batch: j.batch ?? "?", n: j.step, total: j.steps }) : t("bench.loading");
}
