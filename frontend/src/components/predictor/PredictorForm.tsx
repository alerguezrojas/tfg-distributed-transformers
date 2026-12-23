import { useState, type ReactNode } from "react";
import { t as tr, useT } from "../../i18n";
import type { PredictorOptions, PredictorParams } from "../../lib/api";
import { modelName } from "../../lib/names";
import { applyDataset } from "../../lib/predictor";
import { Input, Panel, Select } from "../ui/primitives";
import { Field, NumberField } from "./common";

const OTHER = "__other__";

interface Props {
  options: PredictorOptions;
  params: PredictorParams;
  onChange: (p: PredictorParams) => void;
  /** Without the settings that the recommendation answers: only the network, the GPUs and the data. */
  open?: boolean;
  /** More fields, at the end. */
  children?: ReactNode;
}

/** The configuration the predictor answers for. Every change goes to the address, so the page
 * answers at once and the link reproduces it. */
export function PredictorForm({ options, params, onChange, open, children }: Props) {
  const t = useT();
  const set = <K extends keyof PredictorParams>(key: K, value: PredictorParams[K]) => onChange({ ...params, [key]: value });
  const known = options.models.some((m) => m.name === params.model) || options.seen_models.includes(params.model);
  const [other, setOther] = useState(!known);
  const [name, setName] = useState(params.model);
  const [seen, setSeen] = useState(params.model);
  if (seen !== params.model) {
    setSeen(params.model);
    setName(params.model);
  }
  const l = options.limits;
  const single = params.strategy === "single";
  const gpu = options.gpus.find((g) => g.name === params.gpu);

  return (
    <Panel className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,190px),1fr))] gap-x-5 gap-y-4 p-4">
      <Field label={t("pred.form.model")}>
        <Select
          aria-label={t("pred.form.model")}
          value={other ? OTHER : params.model}
          onChange={(e) => {
            if (e.target.value === OTHER) setOther(true);
            else {
              setOther(false);
              set("model", e.target.value);
            }
          }}
        >
          <optgroup label={t("pred.form.calibrated")}>
            {options.models.map((m) => (
              <option key={m.name} value={m.name}>
                {t("pred.form.modelOpt", { name: modelName(m.name), params: m.params_m })}
              </option>
            ))}
          </optgroup>
          {options.seen_models.length > 0 && (
            <optgroup label={t("pred.form.seen")}>
              {options.seen_models.map((m) => (
                <option key={m} value={m}>
                  {modelName(m)}
                </option>
              ))}
            </optgroup>
          )}
          <option value={OTHER}>{t("pred.form.other")}</option>
        </Select>
      </Field>
      {other && (
        <Field label={t("pred.form.timmName")} hint={t("pred.form.timmHint")}>
          <Input
            aria-label={t("pred.form.timmName")}
            value={name}
            onChange={(e) => setName(e.target.value)}
            onBlur={() => name.trim() && name !== params.model && set("model", name.trim())}
            onKeyDown={(e) => e.key === "Enter" && name.trim() && set("model", name.trim())}
            className="w-full"
          />
        </Field>
      )}
      <Field label={t("pred.form.gpu")} hint={gpu ? gpuHint(gpu) : undefined}>
        <Select aria-label={t("pred.form.gpu")} value={params.gpu} onChange={(e) => set("gpu", e.target.value)}>
          {options.gpus.map((g) => (
            <option key={g.name} value={g.name}>
              {g.name}, {g.vram_gb} GB
            </option>
          ))}
        </Select>
      </Field>
      {!open && <Field label={t("pred.form.strategy")}>
        <Select
          aria-label={t("pred.form.strategy")}
          value={params.strategy}
          onChange={(e) => onChange({ ...params, strategy: e.target.value, n_gpus: e.target.value === "single" ? 1 : Math.max(2, params.n_gpus) })}
        >
          {options.strategies.map((s) => (
            <option key={s} value={s}>
              {s.replace("_", " ")}
            </option>
          ))}
        </Select>
      </Field>}
      <NumberField
        label={t("pred.form.gpus")}
        value={params.n_gpus}
        min={l.n_gpus[0]}
        max={l.n_gpus[1]}
        disabled={single && !open}
        // One GPU and "single" are the same thing in the address.
        onCommit={(v) => v != null && onChange({ ...params, n_gpus: v, strategy: !open ? params.strategy : v === 1 ? "single" : single ? "ddp" : params.strategy })}
      />
      {!open && params.strategy === "pipeline" && (
        <NumberField label={t("pred.form.micro")} value={params.micro_batches} min={l.micro_batches[0]} max={l.micro_batches[1]} onCommit={(v) => v != null && set("micro_batches", v)} />
      )}
      {!open && <Field label={t("pred.form.precision")}>
        <Select aria-label={t("pred.form.precision")} value={params.precision} onChange={(e) => set("precision", e.target.value)}>
          {options.precisions.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </Select>
      </Field>}
      {!open && <NumberField label={t("pred.form.batch")} value={params.batch} min={l.batch[0]} max={l.batch[1]} onCommit={(v) => v != null && set("batch", v)} hint={params.strategy === "ddp" || params.strategy === "heterogeneous" ? t("pred.form.batchHint") : undefined} />}
      <Field label={t("pred.form.imgSize")}>
        <Select aria-label={t("pred.form.imgSize")} value={params.img_size} onChange={(e) => set("img_size", Number(e.target.value))}>
          {options.img_sizes.map((s) => (
            <option key={s} value={s}>
              {s} px
            </option>
          ))}
        </Select>
      </Field>
      <Field label={t("pred.form.dataset")}>
        <Select aria-label={t("pred.form.dataset")} value={params.dataset} onChange={(e) => onChange(applyDataset(params, e.target.value, options))}>
          {options.datasets.map((d) => (
            <option key={d.id} value={d.id}>
              {d.label}
            </option>
          ))}
          <option value="custom">{t("pred.form.otherDataset")}</option>
        </Select>
      </Field>
      <NumberField label={t("pred.form.train")} value={params.train} min={l.train[0]} max={l.train[1]} onCommit={(v) => v != null && set("train", v)} />
      <NumberField label={t("pred.form.val")} value={params.val ?? null} min={l.train[0]} max={l.train[1]} optional hint={t("pred.form.valHint")} onCommit={(v) => set("val", v)} />
      {!open && <NumberField label={t("pred.form.epochs")} value={params.epochs} min={l.epochs[0]} max={l.epochs[1]} onCommit={(v) => v != null && set("epochs", v)} />}
      <Field label={t("pred.form.disk")}>
        <Select aria-label={t("pred.form.disk")} value={params.disk} onChange={(e) => set("disk", e.target.value)}>
          {options.disks.map((d) => (
            <option key={d} value={d}>
              {d === "ram" ? t("pred.form.diskRam") : d}
            </option>
          ))}
        </Select>
      </Field>
      <NumberField label={t("pred.form.rc")} value={params.rc ?? null} min={l.rc[0]} max={l.rc[1]} step={5} optional hint={t("pred.form.rcHint")} onCommit={(v) => set("rc", v)} />
      {children}
    </Panel>
  );
}

function gpuHint(g: PredictorOptions["gpus"][number]): string | undefined {
  if (g.throughput_fit === "transferred") return tr("pred.form.transferred");
  if (!g.power_calibrated) return tr("pred.form.nameplate");
  return undefined;
}
