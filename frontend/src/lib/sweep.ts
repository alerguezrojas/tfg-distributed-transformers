// A sweep: the same training once per value of one setting (docs/web_v2.md, "Barridos").
import type { LaunchOptions, SweepItem } from "./api";
import { strategyOf, type FormState } from "./launch";

export const MIN_VALUES = 2;
export const MAX_VALUES = 12;

/** The image and the network change size together, so neither is varied alone (src/jobs/sweeps.py). */
const NOT_ALONE = ["data.image_size", "model.img_size"];

const FIELDS = ["seed", "model", "batch_size", "precision", "epochs"];

/** What can change from one training to the next: the learning rate first, then the fields of the
 * form and the advanced options. Without the ones the strategy ignores. */
export function sweepKeys(options: LaunchOptions, form: FormState): string[] {
  const fixed = strategyOf(options, form.strategy).fixed_batch_precision;
  const fields = FIELDS.filter((k) => !(fixed && (k === "batch_size" || k === "precision")));
  const lr = options.override_keys.filter((k) => k === "training.lr");
  return [...lr, ...fields, ...options.override_keys.filter((k) => k !== "training.lr" && !NOT_ALONE.includes(k))];
}

/** What was typed, one by one: commas, semicolons, spaces or new lines between values. */
export const splitValues = (text: string): string[] => text.split(/[\s,;]+/).filter(Boolean);

const EXAMPLE: Record<string, string> = {
  "training.lr": "0.0001, 0.0003, 0.001",
  seed: "1, 2, 3",
  model: "vit_tiny_patch16_224, vit_small_patch16_224",
  precision: "fp32, amp",
  epochs: "5, 10",
  "training.grad_checkpointing": "true, false",
  "training.ema_decay": "0.99, 0.999",
};
export const exampleOf = (key: string): string => EXAMPLE[key] ?? "8, 16, 32";

/** The runs of a sweep that exist already, in the order of its values. */
export const runsOf = (items: SweepItem[]): string[] => items.flatMap((i) => (i.run_id ? [i.run_id] : []));

const ended = (items: SweepItem[]) => items.filter((i) => i.state === "finished" && i.best_val != null);
const oneMetric = (items: SweepItem[]) => new Set(items.map((i) => i.metric_name)).size === 1;

/** The value that got furthest, once two or more have finished with the same metric. */
export function bestOf(items: SweepItem[]): SweepItem | null {
  const done = ended(items);
  if (done.length < 2 || !oneMetric(done)) return null;
  const top = Math.max(...done.map((i) => i.best_val!));
  const winners = done.filter((i) => i.best_val === top);
  return winners.length === 1 ? winners[0]! : null;
}

/** Mean and sample standard deviation of the ones that finished (two or more, one metric). */
export function spread(items: SweepItem[]): { n: number; mean: number; sd: number } | null {
  const done = ended(items).map((i) => i.best_val!);
  if (done.length < 2 || !oneMetric(ended(items))) return null;
  const mean = done.reduce((a, b) => a + b, 0) / done.length;
  return { n: done.length, mean, sd: Math.sqrt(done.reduce((a, b) => a + (b - mean) ** 2, 0) / (done.length - 1)) };
}

/** States in which nothing more will change by itself. */
export const settled = (items: SweepItem[]): boolean => !items.some((i) => ["waiting", "launching", "running"].includes(i.state));
