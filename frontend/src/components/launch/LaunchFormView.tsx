import { useId } from "react";
import { t as tt, useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import type { GpuView, LaunchOptions, LoggingPreset } from "../../lib/api";
import { fmtInt } from "../../lib/format";
import { badNumbers, configOf, type DiffKey, strategyAllowed, strategyOf, toggleGpu, withConfig, withStrategy, type FormState, type Preset } from "../../lib/launch";
import { modelName } from "../../lib/names";
import { cn } from "../../lib/utils";
import { Check, Input, Segmented, Select } from "../ui/primitives";
import { WholeInput } from "./common";

type Change = (next: FormState) => void;

/** A part of the form: its title in the margin, its fields beside it. */
function Step({ title, lead, children }: { title: string; lead?: string; children: React.ReactNode }) {
  const id = useId();
  return (
    <div role="group" aria-labelledby={id} className="grid gap-x-8 gap-y-4 border-t border-ink pt-3.5 md:grid-cols-[11rem_minmax(0,1fr)]">
      <div>
        <h2 id={id} className="m-0 text-xl font-semibold tracking-[-0.005em]">{title}</h2>
        {lead && <p className="m-0 mt-1.5 text-ui text-ink-2">{lead}</p>}
      </div>
      <div className="flex min-w-0 flex-col gap-5">{children}</div>
    </div>
  );
}

/** A field the person changed from the run being relaunched: a rule on its left edge. */
const CHANGED = "border-l-2 border-accent pl-2.5";

function Labelled({ label, hint, children, changed }: { label: string; hint?: string; children: React.ReactNode; changed?: boolean }) {
  return (
    <div className={cn("flex min-w-0 flex-col gap-1 text-ui", changed && CHANGED)} data-changed={changed || undefined}>
      <label className="flex min-w-0 flex-col gap-1">
        <span className="text-ink-2">{label}</span>
        {children}
      </label>
      {hint && <span className="text-xs text-ink-2">{hint}</span>}
    </div>
  );
}

const OVERRIDE_HINT: Record<string, MessageKey> = {
  "training.ema_decay": "launch.hint.ema",
  "training.max_hours": "launch.hint.maxHours",
  "training.max_energy_wh": "launch.hint.maxEnergy",
};

const GRID = "grid grid-cols-[repeat(auto-fit,minmax(min(100%,230px),1fr))] gap-x-5 gap-y-4";

/** The four steps of the form. Everything the form holds is in ``form``; the page owns it. */
export function LaunchFormView({ options, form, onChange, preset, changed }: { options: LaunchOptions; form: FormState; onChange: Change; preset: LoggingPreset; changed?: ReadonlySet<DiffKey> }) {
  const t = useT();
  const is = (k: DiffKey) => changed?.has(k) ?? false;
  const set = <K extends keyof FormState>(key: K, value: FormState[K]) => onChange({ ...form, [key]: value });
  const bad = new Set(badNumbers(form));
  const cfg = configOf(options, form.config);
  const strat = strategyOf(options, form.strategy);
  const models = options.models.includes(form.model) || !form.model ? options.models : [form.model, ...options.models];
  const listId = useId();
  const noGpu = options.gpus.length === 0;
  const blocked = options.strategies.filter((s) => !strategyAllowed(options, s));

  return (
    <div className="flex min-w-0 flex-col gap-9">
      <Step title={t("launch.step.what")} lead={t("launch.step.whatLead")}>
        <div className={GRID}>
          <Labelled changed={is("config")} label={t("launch.config")} hint={t("launch.configHint", { dataset: cfg.dataset })}>
            <Select aria-label={t("launch.config")} value={form.config} onChange={(e) => onChange(withConfig(form, options, e.target.value))}>
              {options.configs.map((c) => (
                <option key={c.path} value={c.path}>
                  {c.label}
                </option>
              ))}
            </Select>
          </Labelled>
          <Labelled changed={is("model")} label={t("launch.model")} hint={t("launch.modelHint")}>
            <Input aria-label={t("launch.model")} list={listId} value={form.model} onChange={(e) => set("model", e.target.value)} className="w-full" autoComplete="off" spellCheck={false} />
            <datalist id={listId}>
              {models.map((m) => (
                <option key={m} value={m} label={modelName(m)} />
              ))}
            </datalist>
          </Labelled>
          <WholeInput changed={is("epochs")} label={t("launch.epochs")} value={form.epochs} onChange={(v) => set("epochs", v)} invalid={bad.has("epochs")} hint={t("launch.range", { a: fmtInt(options.limits.epochs[0]), b: fmtInt(options.limits.epochs[1]) })} />
          <WholeInput changed={is("seed")} label={t("launch.seed")} value={form.seed} onChange={(v) => set("seed", v)} invalid={bad.has("seed")} placeholder={t("launch.seedDefault")} />
        </div>
      </Step>

      <Step title={t("launch.step.where")} lead={t("launch.step.whereLead")}>
        <div className="flex flex-col gap-2">
          <Segmented
            label={t("launch.strategy")}
            value={form.strategy}
            options={options.strategies.map((s) => ({ value: s.name, label: s.name.replace("_", " "), muted: !strategyAllowed(options, s) }))}
            onChange={(name) => onChange(withStrategy(form, options, name))}
          />
          {blocked.length > 0 && (
            <ul className="m-0 flex list-none flex-col gap-0.5 p-0 text-xs text-ink-2">
              {blocked.map((s) => (
                <li key={s.name}>
                  {s.name.replace("_", " ")}: {s.reason}
                </li>
              ))}
            </ul>
          )}
        </div>
        {noGpu ? (
          <div className="flex flex-col gap-3">
            <p className="m-0 text-ui text-ink-2">{options.gpus_note}</p>
            <div className={GRID}>
              <Labelled label={t("launch.estGpu")} hint={t("launch.estGpuHint")}>
                <Select aria-label={t("launch.estGpu")} value={form.estGpu} onChange={(e) => set("estGpu", e.target.value)}>
                  {options.estimate_gpus.map((g) => (
                    <option key={g} value={g}>
                      {g}
                    </option>
                  ))}
                </Select>
              </Labelled>
              {strat.max_gpus !== 1 && <WholeInput label={t("launch.estN")} value={form.estN} onChange={(v) => set("estN", v)} invalid={bad.has("estN")} placeholder="2" />}
            </div>
          </div>
        ) : (
          <fieldset className="m-0 flex min-w-0 flex-col gap-2 border-0 p-0">
            <legend className="mb-2 p-0 text-ui text-ink-2">
              {strat.max_gpus === 1 ? t("launch.gpusOne") : t("launch.gpusMany", { n: strat.min_gpus })}
            </legend>
            <div className="grid grid-cols-[repeat(auto-fill,minmax(min(100%,230px),1fr))] gap-3">
              {options.gpus.map((g) => (
                <GpuCard key={g.index} gpu={g} checked={form.gpus.includes(g.index)} onToggle={() => set("gpus", toggleGpu(form.gpus, g.index, strat.max_gpus))} />
              ))}
            </div>
          </fieldset>
        )}
      </Step>

      <Step title={t("launch.step.how")} lead={t("launch.step.howLead")}>
        <div className={GRID}>
          <WholeInput changed={is("batch")} label={t("launch.batch")} value={form.batch} onChange={(v) => set("batch", v)} invalid={bad.has("batch")} disabled={strat.fixed_batch_precision} hint={strat.fixed_batch_precision ? strat.note : t("launch.batchHint")} />
          <Labelled changed={is("precision")} label={t("launch.precision")} hint={strat.fixed_batch_precision ? strat.note : t("launch.precisionHint")}>
            <Select aria-label={t("launch.precision")} value={form.precision} disabled={strat.fixed_batch_precision} onChange={(e) => set("precision", e.target.value)}>
              {options.precisions.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </Select>
          </Labelled>
          {form.strategy === "pipeline" && <WholeInput changed={is("micro")} label={t("launch.micro")} value={form.micro} onChange={(v) => set("micro", v)} invalid={bad.has("micro")} placeholder={t("launch.microDefault")} />}
        </div>
        <details className="group rounded-[2px] bg-surface-2 px-4 py-3">
          <summary className="cursor-pointer text-ui font-medium">{t("launch.advanced")}</summary>
          <p className="m-0 mt-2 text-xs text-ink-2">{t("launch.advancedLead")}</p>
          <div className={cn(GRID, "mt-3")}>
            {options.override_keys.map((k) => (
              <Labelled key={k} label={k} hint={OVERRIDE_HINT[k] && t(OVERRIDE_HINT[k])}>
                <Input aria-label={k} value={form.overrides[k] ?? ""} onChange={(e) => set("overrides", { ...form.overrides, [k]: e.target.value })} className="w-full" autoComplete="off" spellCheck={false} />
              </Labelled>
            ))}
            <WholeInput label={t("launch.nTrain")} hint={t("launch.nTrainHint")} value={form.nTrain} onChange={(v) => set("nTrain", v)} invalid={bad.has("nTrain")} />
          </div>
        </details>
      </Step>

      <Step title={t("launch.step.log")} lead={t("launch.step.logLead")}>
        <Segmented<Preset>
          label={t("launch.preset")}
          value={form.preset}
          options={[
            { value: "basic", label: t("launch.preset.basic") },
            { value: "full", label: t("launch.preset.full") },
            { value: "custom", label: t("launch.preset.custom") },
          ]}
          onChange={(v) => set("preset", v)}
        />
        {form.preset === "custom" && <CustomLogging options={options} form={form} onChange={onChange} />}
        <p className="m-0 text-ui text-ink-2">{presetLine(preset)}</p>
      </Step>
    </div>
  );
}

/** "trace simple, monitor, layers confusion, ..." for the logging the server will apply. */
function presetLine(p: LoggingPreset): string {
  const parts = [`${tt("launch.log.trace")} ${p.trace}`];
  if (p.monitor) parts.push(tt("launch.log.monitor"));
  if (p.layers.length) parts.push(`${tt("launch.log.layers")} ${p.layers.join(", ")}`);
  if (p.fn.length) parts.push(`${tt("launch.log.fn")} ${p.fn.join(", ")}`);
  if (p.inspect.length) parts.push(`${tt("launch.log.inspect")} ${p.inspect.join(", ")}`);
  return parts.join(", ");
}
function GpuCard({ gpu, checked, onToggle }: { gpu: GpuView; checked: boolean; onToggle: () => void }) {
  const t = useT();
  const used = gpu.memory_total_gb > 0 ? Math.min(100, (100 * gpu.memory_used_gb) / gpu.memory_total_gb) : 0;
  return (
    <label className={cn("flex cursor-pointer flex-col gap-2 rounded-[2px] border bg-surface px-4 py-3 text-ui has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-accent", checked ? "border-ink bg-accent-soft" : "border-rule-strong hover:bg-surface-2")}>
      <span className="flex items-center gap-2.5">
        <input type="checkbox" checked={checked} onChange={onToggle} className="size-4 shrink-0 cursor-pointer accent-accent" />
        <span className="min-w-0 font-medium [overflow-wrap:anywhere]">
          {t("launch.gpuName", { index: gpu.index, name: gpu.name })}
        </span>
      </span>
      <span className="h-1.5 w-full bg-surface-2" aria-hidden>
        <span className="block h-full bg-ink-2" style={{ width: `${used}%` }} />
      </span>
      <span className="text-xs text-ink-2">
        {t("launch.gpuMemory", { free: fmtInt(gpu.free_gb, 1), total: fmtInt(gpu.memory_total_gb, 1) })}
        {", "}
        {t("launch.gpuUse", { pct: gpu.utilization_pct })}
      </span>
      <span className="text-xs text-ink-2">{gpu.free ? t("launch.gpuFree") : t(gpu.processes === 1 ? "launch.gpuBusy1" : "launch.gpuBusy", { n: gpu.processes })}</span>
    </label>
  );
}

function CustomLogging({ options, form, onChange }: { options: LaunchOptions; form: FormState; onChange: Change }) {
  const t = useT();
  const strat = strategyOf(options, form.strategy);
  const c = form.custom;
  const setC = (patch: Partial<FormState["custom"]>) => onChange({ ...form, custom: { ...c, ...patch } });
  const toggle = (list: string[], v: string) => (list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);
  const group = (label: string, all: string[], chosen: string[], key: "layers" | "fn" | "inspect", disabled = false, why = "") => (
    <fieldset className="m-0 flex min-w-0 flex-col gap-1.5 border-0 p-0">
      <legend className={cn("mb-1 p-0 text-ui text-ink-2", disabled && "opacity-60")}>{label}</legend>
      {all.map((v) => (
        <Check key={v} label={v} checked={chosen.includes(v)} disabled={disabled} onChange={() => setC({ [key]: toggle(chosen, v) })} />
      ))}
      {disabled && why && <span className="text-xs text-ink-2">{why}</span>}
    </fieldset>
  );
  return (
    <div className={GRID}>
      <div className="flex flex-col gap-3">
        <Check label={t("launch.log.monitorLong")} checked={c.monitor} onChange={(e) => setC({ monitor: e.target.checked })} />
        <Labelled label={t("launch.log.trace")}>
          <Select aria-label={t("launch.log.trace")} value={c.trace} onChange={(e) => setC({ trace: e.target.value })}>
            {strat.trace_choices.map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </Select>
        </Labelled>
      </div>
      {group(t("launch.log.layers"), options.layers, c.layers, "layers")}
      {group(t("launch.log.fn"), options.fns, c.fn, "fn")}
      {group(t("launch.log.inspect"), options.inspects, c.inspect, "inspect", !strat.inspect_supported, t("launch.log.noInspect", { strategy: strat.name.replace("_", " ") }))}
    </div>
  );
}
