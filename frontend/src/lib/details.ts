// The readable summary at the top of "Run details": a few rows built from the settings the API
// returns (the manifest's configuration, or the log's `Configuración:` line for old runs). A row
// whose source is missing is left out; nothing is guessed.
import type { RunDetail } from "./api";
import { modelName } from "./names";
import { fmtDuration } from "./utils";

export type DetailRow = readonly [label: string, value: string];

/** Value of the first setting that exists, looking for each name in order. */
function setting(detail: RunDetail, ...names: string[]): string | undefined {
  for (const name of names) {
    const found = detail.settings.find((s) => s.name === name);
    if (found && found.value !== "" && found.value !== "None") return found.value;
  }
  return undefined;
}

/** '1e-06' -> '0.000001'; a number already in decimal ('1.0', '0.0001') or text is kept. */
export function fmtPlain(value: string): string {
  const n = Number(value);
  if (!/e/i.test(value) || !Number.isFinite(n)) return value;
  return n.toLocaleString("en-US", { maximumFractionDigits: 12, useGrouping: false });
}

const PRECISION: Record<string, string> = {
  amp: "mixed precision (AMP)",
  fp32: "full precision (FP32)",
  bf16: "bfloat16",
  fp16: "half precision (FP16)",
};

/** 'amp' -> 'mixed precision (AMP)'; anything else as it is. */
export function precisionLabel(value: string): string {
  return PRECISION[value.toLowerCase()] ?? value;
}

/** 'Tesla V100-PCIE-32GB' or '2 × Tesla T4' (identical devices are counted). */
export function devicesLabel(devices: string[]): string {
  const counts = new Map<string, number>();
  for (const d of devices) counts.set(d, (counts.get(d) ?? 0) + 1);
  return [...counts].map(([name, n]) => (n > 1 ? `${n} × ${name}` : name)).join(", ");
}

/** '7,433 and 1,593' -> '7,433 train, 1,593 validation'. */
function samples(text: string): string {
  const m = /^([\d,]+) and ([\d,]+)$/.exec(text);
  return m ? `${m[1]} train, ${m[2]} validation` : text;
}

/** Whole watt-hours with one decimal ('147.9 Wh'). */
export const fmtEnergy = (kwh: number): string => `${(kwh * 1000).toFixed(1)} Wh`;

/** The rows of the summary, in reading order: what was trained, on what, how and where. */
export function detailRows(detail: RunDetail): DetailRow[] {
  const { run, verdict } = detail;
  const rows: DetailRow[] = [];
  const add = (label: string, value: string | undefined | null) => {
    if (value) rows.push([label, value]);
  };

  const id = setting(detail, "model.name", "Model") ?? run.model;
  if (id) add("Model", modelName(id) === id ? id : `${modelName(id)} (${id})`);

  // Only the model input: `data.size` is the resolution of the source files (MedMNIST stores 28 px
  // and resizes to 224), so it is not what the model sees.
  const side = setting(detail, "model.img_size", "data.image_size");
  add("Input", side ? `${side} × ${side} px` : undefined);
  add("Data", samples(setting(detail, "Train and val samples") ?? ""));

  const lr = setting(detail, "training.lr", "lr");
  if (lr) {
    const lrMin = setting(detail, "training.lr_min");
    const warm = setting(detail, "training.warmup_epochs");
    const decay = setting(detail, "training.llrd_decay");
    const parts = [lrMin ? `${fmtPlain(lr)} to ${fmtPlain(lrMin)}` : fmtPlain(lr)];
    if (warm && Number(warm) > 0) parts.push(`warm-up ${warm} ${Number(warm) === 1 ? "epoch" : "epochs"}`);
    if (decay) parts.push(`layer decay ${fmtPlain(decay)}`);
    add("Learning rate", parts.join(", "));
  }

  const batch = setting(detail, "training.batch_size") ?? setting(detail, "batch");
  const precision = setting(detail, "training.precision", "precision") ?? run.precision;
  const gpus = detail.devices.length;
  const perGpu = batch && gpus > 1 && run.mode !== "single" && Number.isFinite(Number(batch));
  const batchText = perGpu ? `${batch} per GPU (${Number(batch) * gpus} in all)` : batch;
  add("Batch and precision", [batchText, precision ? precisionLabel(precision) : undefined].filter(Boolean).join(", "));

  const regular = [
    ["Weight decay", setting(detail, "training.weight_decay")],
    ["dropout", setting(detail, "model.dropout")],
    ["gradient clip", setting(detail, "training.grad_clip")],
  ].flatMap(([name, v]) => (v ? [`${name} ${fmtPlain(v)}`] : []));
  add("Regularisation", regular.join(", "));

  add("Hardware", devicesLabel(detail.devices));
  // Wall-clock time per epoch: `epoch_time_s` covers only train + validation and leaves out the
  // monitor, the inspection and the checkpoint, so it does not add up to the duration.
  const perEpoch = run.duration_s != null && run.epochs_done > 0 ? run.duration_s / run.epochs_done : null;
  if (run.duration_s != null) {
    add("Duration", fmtDuration(run.duration_s) + (perEpoch != null ? `, about ${Math.round(perEpoch)} s per epoch, everything included` : ""));
  }
  if (run.energy_kwh != null) add("GPU energy", fmtEnergy(run.energy_kwh));
  if (verdict.best_epoch != null) add("Best epoch", `${verdict.best_epoch}, selected by validation ${detail.metric_name}`);
  add("Seed", setting(detail, "Seed", "training.seed", "seed"));
  return rows;
}

/** The settings whose name or value contains ``term`` (case-insensitive); all of them without one. */
export function filterSettings<T extends { name: string; value: string }>(settings: T[], term: string): T[] {
  const needle = term.trim().toLowerCase();
  return needle ? settings.filter((s) => `${s.name} ${s.value}`.toLowerCase().includes(needle)) : settings;
}
