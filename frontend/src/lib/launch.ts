// State and logic of the Launch form without React: defaults of a config, the request body, the
// choices a strategy leaves open and the idempotency key.
import type { ConfigChoice, LaunchForm, LaunchOptions, StrategyChoice } from "./api";

export type Preset = "basic" | "full" | "custom";

export interface CustomLogging {
  monitor: boolean;
  trace: string;
  layers: string[];
  fn: string[];
  inspect: string[];
}

/** What the person typed. Numbers stay text until sent, so a half-typed value is not lost. */
export interface FormState {
  config: string;
  model: string;
  epochs: string;
  seed: string;
  strategy: string;
  gpus: number[];
  batch: string;
  precision: string;
  micro: string;
  preset: Preset;
  custom: CustomLogging;
  overrides: Record<string, string>;
  nTrain: string;
  estGpu: string;
  estN: string;
}

const text = (v: number | null | undefined) => (v == null ? "" : String(v));

function firstOf<T>(items: T[], what: string): T {
  const [first] = items;
  if (first === undefined) throw new Error(`the server offered no ${what}`);
  return first;
}

export function configOf(options: LaunchOptions, path: string): ConfigChoice {
  return options.configs.find((c) => c.path === path) ?? firstOf(options.configs, "config");
}

export function strategyOf(options: LaunchOptions, name: string): StrategyChoice {
  return options.strategies.find((s) => s.name === name) ?? firstOf(options.strategies, "strategy");
}

/** With no GPU on the machine every strategy can be estimated; otherwise only those it can run. */
export function strategyAllowed(options: LaunchOptions, s: StrategyChoice): boolean {
  return options.gpus.length === 0 || s.enabled;
}

/** The values a config declares (the form follows them until the person changes one). */
export function withConfig(form: FormState, options: LaunchOptions, path: string): FormState {
  const c = configOf(options, path);
  return { ...form, config: c.path, model: c.model ?? "", epochs: text(c.epochs), seed: text(c.seed), batch: text(c.batch_size), precision: c.precision, overrides: {}, nTrain: "" };
}

/** The GPUs to preselect for a strategy, and the trace it has. */
export function withStrategy(form: FormState, options: LaunchOptions, name: string): FormState {
  const s = strategyOf(options, name);
  const trace = s.trace_choices.includes(form.custom.trace) ? form.custom.trace : (s.trace_choices.at(-1) ?? "simple");
  return {
    ...form,
    strategy: s.name,
    gpus: options.default_gpus[s.name] ?? [],
    micro: s.name === "pipeline" ? form.micro : "",
    custom: { ...form.custom, trace, inspect: s.inspect_supported ? form.custom.inspect : [] },
  };
}

export function initialForm(options: LaunchOptions): FormState {
  const base: FormState = {
    config: "", model: "", epochs: "", seed: "", strategy: "", gpus: [], batch: "", precision: "amp", micro: "", preset: "basic",
    custom: { monitor: false, trace: "simple", layers: [], fn: [], inspect: [] },
    overrides: {}, nTrain: "", estGpu: options.estimate_gpus.includes("Tesla T4") ? "Tesla T4" : (options.estimate_gpus[0] ?? ""), estN: "",
  };
  const first = options.strategies.find((s) => strategyAllowed(options, s)) ?? firstOf(options.strategies, "strategy");
  return withStrategy(withConfig(base, options, firstOf(options.configs, "config").path), options, first.name);
}

/** Pick or drop a GPU: a strategy that uses one GPU replaces the choice. */
export function toggleGpu(gpus: number[], index: number, max: number | null): number[] {
  if (gpus.includes(index)) return gpus.filter((g) => g !== index);
  if (max === 1) return [index];
  return [...gpus, index].sort((a, b) => a - b);
}

const WHOLE = /^\d+$/;

/** Which numeric boxes hold something that is not a whole number (the form is not sent then). */
export function badNumbers(f: FormState): string[] {
  const boxes: [string, string][] = [["epochs", f.epochs], ["seed", f.seed], ["batch", f.batch], ["micro", f.micro], ["nTrain", f.nTrain], ["estN", f.estN]];
  return boxes.filter(([, v]) => v.trim() !== "" && !WHOLE.test(v.trim())).map(([k]) => k);
}

const num = (v: string): number | null => (v.trim() === "" ? null : Number(v));

/** The body of /api/launch/check (and, with a key, of /api/launch). */
export function toBody(f: FormState, options: LaunchOptions): LaunchForm {
  const s = strategyOf(options, f.strategy);
  const overrides = Object.fromEntries(Object.entries(f.overrides).filter(([, v]) => v.trim() !== "").map(([k, v]) => [k, v.trim()]));
  return {
    strategy: f.strategy,
    config: f.config,
    model: f.model.trim() || null,
    epochs: num(f.epochs),
    seed: num(f.seed),
    batch_size: s.fixed_batch_precision ? null : num(f.batch),
    precision: s.fixed_batch_precision ? null : f.precision,
    gpus: f.gpus,
    micro_batches: f.strategy === "pipeline" ? num(f.micro) : null,
    // Only "custom" reads the options; the others ride along at their defaults.
    logging: f.preset === "custom" ? { preset: "custom", ...f.custom } : { preset: f.preset, monitor: false, trace: "simple" },
    overrides,
    n_train: num(f.nTrain),
    estimate_gpu: options.gpus.length === 0 ? f.estGpu || null : null,
    estimate_n_gpus: options.gpus.length === 0 ? num(f.estN) : null,
  };
}

/** A new idempotency key (the server accepts 16 to 64 letters, digits, ``_`` and ``-``). */
export function newKey(): string {
  const c = typeof crypto === "object" ? crypto : undefined;
  if (c && typeof c.randomUUID === "function") return c.randomUUID().replaceAll("-", "");
  return Array.from({ length: 32 }, () => Math.floor(Math.random() * 16).toString(16)).join("");
}

/** The states of a job in the order of the filter. */
export const JOB_TONE = { running: "info", finished: "ok", failed: "error", unknown: "neutral" } as const;

/** Poll a job while it runs or has only just started (it is "unknown" until its process shows). */
export function jobInterval(status: string | undefined, startedS: number | undefined, nowMs: number): number | false {
  if (status === "running") return 3000;
  if (status === "unknown" && startedS != null && nowMs / 1000 - startedS < 90) return 3000;
  return false;
}

// ── Relaunch with changes ────────────────────────────────────────────────────────────────

export interface From {
  kind: "run" | "job";
  id: string;
}

/** ``?from=run:<id>`` or ``?from=job:<id>`` of the Launch page; ``null`` for anything else. */
export function parseFrom(value: string | null): From | null {
  const m = /^(run|job):(.+)$/.exec(value ?? "");
  return m ? { kind: m[1] as From["kind"], id: m[2]! } : null;
}

/** What Explore asks Launch to start with. */
export interface Start {
  config: string | null;
  model: string | null;
  /** The network was prepared for another image size: build it for the one of the config. */
  resize: boolean;
}

/** ``?config=``, ``?model=`` and ``?resize=1``; ``null`` without any of the first two. */
export function parseStart(search: URLSearchParams): Start | null {
  const [config, model] = [search.get("config"), search.get("model")];
  return config || model ? { config, model, resize: search.get("resize") === "1" } : null;
}

/** A fresh form on that config or network; a config this machine does not offer is left out. */
export function startForm(options: LaunchOptions, start: Start | null): FormState {
  const form = initialForm(options);
  if (!start) return form;
  const known = options.configs.some((c) => c.path === start.config);
  const on = known ? withConfig(form, options, start.config!) : form;
  if (!start.model) return on;
  const side = configOf(options, on.config).img_size ?? 224;
  return { ...on, model: start.model, overrides: start.resize ? { ...on.overrides, "model.img_size": String(side) } : on.overrides };
}

/** The link that opens Launch with the form filled from a run or a job. */
export const relaunchPath = (kind: From["kind"], id: string) => `/launch?from=${kind}:${encodeURIComponent(id)}`;

const textOf = (v: number | null | undefined) => (v == null ? "" : String(v));

/** The form of an earlier run or job, on top of the form a fresh page would start with: what the
 * server could not rebuild (a config that is gone, a strategy this version lacks) keeps the default. */
export function applyPrefill(options: LaunchOptions, f: LaunchForm): FormState {
  let s = initialForm(options);
  if (options.configs.some((c) => c.path === f.config)) s = withConfig(s, options, f.config);
  if (options.strategies.some((x) => x.name === f.strategy)) s = withStrategy(s, options, f.strategy);
  const log = f.logging ?? { preset: "basic" };
  return {
    ...s,
    model: f.model ?? s.model,
    epochs: f.epochs != null ? textOf(f.epochs) : s.epochs,
    seed: f.seed != null ? textOf(f.seed) : s.seed,
    batch: f.batch_size != null ? textOf(f.batch_size) : s.batch,
    precision: f.precision ?? s.precision,
    micro: f.micro_batches != null ? textOf(f.micro_batches) : s.micro,
    gpus: f.gpus && f.gpus.length > 0 ? f.gpus : s.gpus,
    overrides: { ...f.overrides },
    preset: log.preset ?? "basic",
    custom: log.preset === "custom" ? { monitor: log.monitor ?? false, trace: log.trace ?? "simple", layers: log.layers ?? [], fn: log.fn ?? [], inspect: log.inspect ?? [] } : s.custom,
  };
}

export type DiffKey = "config" | "model" | "epochs" | "seed" | "strategy" | "gpus" | "batch" | "precision" | "micro" | "preset" | "custom" | "overrides";

export interface Changed {
  key: DiffKey;
  from: string;
  to: string;
}

const customText = (c: CustomLogging) => [`trace ${c.trace}`, c.monitor ? "monitor" : "", ...c.layers, ...c.fn, ...c.inspect].filter(Boolean).join(" ");
const overridesText = (o: Record<string, string>) =>
  Object.entries(o)
    .filter(([, v]) => v.trim() !== "")
    .map(([k, v]) => `${k}=${v.trim()}`)
    .sort()
    .join(", ");

/** What the person changed since the form was filled from the original, field by field. */
export function diffForm(base: FormState, now: FormState): Changed[] {
  const rows: [DiffKey, string, string][] = [
    ["config", base.config, now.config],
    ["strategy", base.strategy, now.strategy],
    ["model", base.model.trim(), now.model.trim()],
    ["epochs", base.epochs.trim(), now.epochs.trim()],
    ["seed", base.seed.trim(), now.seed.trim()],
    ["batch", base.batch.trim(), now.batch.trim()],
    ["precision", base.precision, now.precision],
    ["micro", base.micro.trim(), now.micro.trim()],
    ["gpus", base.gpus.join(", "), now.gpus.join(", ")],
    ["preset", base.preset, now.preset],
    ["custom", base.preset === "custom" ? customText(base.custom) : "", now.preset === "custom" ? customText(now.custom) : ""],
    ["overrides", overridesText(base.overrides), overridesText(now.overrides)],
  ];
  return rows.filter(([key, a, b]) => a !== b && !(key === "custom" && (base.preset !== "custom" || now.preset !== "custom"))).map(([key, from, to]) => ({ key, from: from || "-", to: to || "-" }));
}
