// The readable summary at the top of "Run details": a few rows built from the settings the API
// returns (the manifest's configuration, or the log's `Configuración:` line for old runs). A row
// whose source is missing is left out; nothing is guessed.
import type { RunDetail } from "./api";
import { t } from "../i18n";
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

const PRECISION = {
  amp: "precision.amp",
  fp32: "precision.fp32",
  bf16: "precision.bf16",
  fp16: "precision.fp16",
} as const;

/** 'amp' -> 'mixed precision (AMP)'; anything else as it is. */
export function precisionLabel(value: string): string {
  const key = PRECISION[value.toLowerCase() as keyof typeof PRECISION];
  return key ? t(key) : value;
}

/** 'Tesla V100-PCIE-32GB' or '2 × Tesla T4' (identical devices are counted). */
export function devicesLabel(devices: string[]): string {
  const counts = new Map<string, number>();
  for (const d of devices) counts.set(d, (counts.get(d) ?? 0) + 1);
  return [...counts].map(([name, n]) => (n > 1 ? `${n} × ${name}` : name)).join(", ");
}

/** The hardware row. `devices` are the GPUs the rank 0 process could see, not the ones used:
 * `gpus_used` (from the world size or the strategy) says which, and when it does not match the
 * visible ones the row says so instead of presenting them as the hardware of the run. */
export function hardwareLabel(devices: string[], used: number | null | undefined): string {
  const visible = devicesLabel(devices);
  if (!visible) return "";
  if (used == null) return t("details.hardwareVisible", { devices: visible });
  if (used === devices.length) return visible;
  if (used < devices.length) return t("details.hardwareSubset", { used, devices: visible });
  return t("details.hardwareMore", { used, devices: visible });
}

/** '7,433 and 1,593' (or '7 433 y 1 593', as the server writes it in Spanish) -> '7,433 train,
 * 1,593 validation'. */
function samples(text: string): string {
  const m = /^([\d,\u202f ]+) (?:and|y) ([\d,\u202f ]+)$/.exec(text);
  return m ? t("details.samples", { train: m[1] ?? "", val: m[2] ?? "" }) : text;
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

  const id = setting(detail, "model.name", "Model", "Modelo") ?? run.model;
  if (id) add(t("details.model"), modelName(id) === id ? id : `${modelName(id)} (${id})`);

  // Only the model input: `data.size` is the resolution of the source files (MedMNIST stores 28 px
  // and resizes to 224), so it is not what the model sees.
  const side = setting(detail, "model.img_size", "data.image_size");
  add(t("details.input"), side ? `${side} × ${side} px` : undefined);
  add(t("details.data"), samples(setting(detail, "Train and val samples", "Muestras de entrenamiento y validación") ?? ""));

  const lr = setting(detail, "training.lr", "lr");
  if (lr) {
    const lrMin = setting(detail, "training.lr_min");
    const warm = setting(detail, "training.warmup_epochs");
    const decay = setting(detail, "training.llrd_decay");
    const parts = [lrMin ? t("details.lrRange", { from: fmtPlain(lr), to: fmtPlain(lrMin) }) : fmtPlain(lr)];
    if (warm && Number(warm) > 0) parts.push(t(Number(warm) === 1 ? "details.warm1" : "details.warmN", { n: warm }));
    if (decay) parts.push(t("details.decay", { value: fmtPlain(decay) }));
    add(t("details.lr"), parts.join(", "));
  }

  const batch = setting(detail, "training.batch_size") ?? setting(detail, "batch");
  const precision = setting(detail, "training.precision", "precision") ?? run.precision;
  const gpus = detail.gpus_used ?? detail.devices.length;
  const perGpu = batch && gpus > 1 && run.mode === "ddp" && Number.isFinite(Number(batch));
  const batchText = perGpu ? t("details.perGpu", { batch: batch ?? "", total: Number(batch) * gpus }) : batch;
  add(t("details.batchPrecision"), [batchText, precision ? precisionLabel(precision) : undefined].filter(Boolean).join(", "));

  const regular = [
    [t("details.weightDecay"), setting(detail, "training.weight_decay")],
    [t("details.dropout"), setting(detail, "model.dropout")],
    [t("details.gradClip"), setting(detail, "training.grad_clip")],
  ].flatMap(([name, v]) => (v ? [`${name} ${fmtPlain(v)}`] : []));
  add(t("details.regularisation"), regular.join(", "));

  add(t("details.hardware"), hardwareLabel(detail.devices, detail.gpus_used));
  // Nothing when the run did not record the commit; "uncommitted changes" only when it says so.
  if (detail.git_commit) add(t("details.code"), detail.git_dirty ? t("details.codeDirty", { commit: detail.git_commit }) : detail.git_commit);
  // Wall-clock time per epoch: `epoch_time_s` covers only train + validation and leaves out the
  // monitor, the inspection and the checkpoint, so it does not add up to the duration.
  const perEpoch = run.duration_s != null && run.epochs_done > 0 ? run.duration_s / run.epochs_done : null;
  if (run.duration_s != null) {
    const duration = fmtDuration(run.duration_s);
    add(t("details.duration"), perEpoch != null ? t("details.perEpoch", { duration, s: Math.round(perEpoch) }) : duration);
  }
  if (run.energy_kwh != null) add(t("details.energy"), fmtEnergy(run.energy_kwh));
  if (verdict.best_epoch != null) add(t("details.bestEpoch"), t("details.bestEpochValue", { epoch: verdict.best_epoch, metric: detail.metric_name }));
  add(t("details.seed"), setting(detail, "Seed", "Semilla", "training.seed", "seed"));
  return rows;
}

/** The settings whose name or value contains ``term`` (case-insensitive); all of them without one. */
export function filterSettings<T extends { name: string; value: string }>(settings: T[], term: string): T[] {
  const needle = term.trim().toLowerCase();
  return needle ? settings.filter((s) => `${s.name} ${s.value}`.toLowerCase().includes(needle)) : settings;
}
