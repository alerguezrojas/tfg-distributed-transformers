import { useState } from "react";
import type { PredictorOptions, PredictorParams } from "../../lib/api";
import { modelName } from "../../lib/names";
import { applyDataset } from "../../lib/predictor";
import { Input, Panel, Select } from "../ui/primitives";
import { Field, NumberField } from "./common";

const OTHER = "__other__";

/** The configuration the predictor answers for. Every change goes to the address, so the page
 * answers at once and the link reproduces it. */
export function PredictorForm({ options, params, onChange }: { options: PredictorOptions; params: PredictorParams; onChange: (p: PredictorParams) => void }) {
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
    <Panel className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,190px),1fr))] gap-x-5 gap-y-4 px-6 py-6 sm:px-7">
      <Field label="Model">
        <Select
          aria-label="Model"
          value={other ? OTHER : params.model}
          onChange={(e) => {
            if (e.target.value === OTHER) setOther(true);
            else {
              setOther(false);
              set("model", e.target.value);
            }
          }}
        >
          <optgroup label="Calibrated">
            {options.models.map((m) => (
              <option key={m.name} value={m.name}>
                {modelName(m.name)}, {m.params_m} M parameters
              </option>
            ))}
          </optgroup>
          {options.seen_models.length > 0 && (
            <optgroup label="From your runs, profiled">
              {options.seen_models.map((m) => (
                <option key={m} value={m}>
                  {modelName(m)}
                </option>
              ))}
            </optgroup>
          )}
          <option value={OTHER}>Another timm model...</option>
        </Select>
      </Field>
      {other && (
        <Field label="timm model name" hint="Profiled the first time (a few seconds).">
          <Input
            aria-label="timm model name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            onBlur={() => name.trim() && name !== params.model && set("model", name.trim())}
            onKeyDown={(e) => e.key === "Enter" && name.trim() && set("model", name.trim())}
            className="w-full"
          />
        </Field>
      )}
      <Field label="GPU" hint={gpu ? gpuHint(gpu) : undefined}>
        <Select aria-label="GPU" value={params.gpu} onChange={(e) => set("gpu", e.target.value)}>
          {options.gpus.map((g) => (
            <option key={g.name} value={g.name}>
              {g.name}, {g.vram_gb} GB
            </option>
          ))}
        </Select>
      </Field>
      <Field label="Strategy">
        <Select
          aria-label="Strategy"
          value={params.strategy}
          onChange={(e) => onChange({ ...params, strategy: e.target.value, n_gpus: e.target.value === "single" ? 1 : Math.max(2, params.n_gpus) })}
        >
          {options.strategies.map((s) => (
            <option key={s} value={s}>
              {s.replace("_", " ")}
            </option>
          ))}
        </Select>
      </Field>
      <NumberField label="GPUs" value={params.n_gpus} min={l.n_gpus[0]} max={l.n_gpus[1]} disabled={single} onCommit={(v) => v != null && set("n_gpus", v)} />
      {params.strategy === "pipeline" && (
        <NumberField label="Micro-batches" value={params.micro_batches} min={l.micro_batches[0]} max={l.micro_batches[1]} onCommit={(v) => v != null && set("micro_batches", v)} />
      )}
      <Field label="Precision">
        <Select aria-label="Precision" value={params.precision} onChange={(e) => set("precision", e.target.value)}>
          {options.precisions.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </Select>
      </Field>
      <NumberField label="Batch (all GPUs)" value={params.batch} min={l.batch[0]} max={l.batch[1]} onCommit={(v) => v != null && set("batch", v)} hint={params.strategy === "ddp" || params.strategy === "heterogeneous" ? "Split across the GPUs." : undefined} />
      <Field label="Image size">
        <Select aria-label="Image size" value={params.img_size} onChange={(e) => set("img_size", Number(e.target.value))}>
          {options.img_sizes.map((s) => (
            <option key={s} value={s}>
              {s} px
            </option>
          ))}
        </Select>
      </Field>
      <Field label="Dataset">
        <Select aria-label="Dataset" value={params.dataset} onChange={(e) => onChange(applyDataset(params, e.target.value, options))}>
          {options.datasets.map((d) => (
            <option key={d.id} value={d.id}>
              {d.label}
            </option>
          ))}
          <option value="custom">Another dataset</option>
        </Select>
      </Field>
      <NumberField label="Train images" value={params.train} min={l.train[0]} max={l.train[1]} onCommit={(v) => v != null && set("train", v)} />
      <NumberField label="Validation images" value={params.val ?? null} min={l.train[0]} max={l.train[1]} optional hint="Empty: about half the train images." onCommit={(v) => set("val", v)} />
      <NumberField label="Epochs" value={params.epochs} min={l.epochs[0]} max={l.epochs[1]} onCommit={(v) => v != null && set("epochs", v)} />
      <Field label="Disk">
        <Select aria-label="Disk" value={params.disk} onChange={(e) => set("disk", e.target.value)}>
          {options.disks.map((d) => (
            <option key={d} value={d}>
              {d}
            </option>
          ))}
        </Select>
      </Field>
      <NumberField label="Measured img/s" value={params.rc ?? null} min={l.rc[0]} max={l.rc[1]} step={5} optional hint="One GPU, fp32, from a benchmark. Empty: none." onCommit={(v) => set("rc", v)} />
    </Panel>
  );
}

function gpuHint(g: PredictorOptions["gpus"][number]): string | undefined {
  if (g.throughput_fit === "transferred") return "Mixed precision is moved here from another GPU by its datasheet.";
  if (!g.power_calibrated) return "Power is a nameplate estimate.";
  return undefined;
}
