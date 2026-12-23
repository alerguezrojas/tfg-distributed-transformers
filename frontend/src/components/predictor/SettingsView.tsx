import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { api, type PredictorOptions, type PredictorParams, type RecommendView } from "../../lib/api";
import { modelName } from "../../lib/names";
import { boundText, fmtGb, fmtSpan, fmtWh, HOURS, trustLine, type ViewKey } from "../../lib/predictor";
import { cn } from "../../lib/utils";
import { Notice } from "../inside/common";
import { KpiStrip, type Kpi } from "../overview/KpiStrip";
import { Button, NoteList, TD, TH } from "../ui/primitives";
import { Block, NumberField } from "./common";
import { PredictorForm } from "./PredictorForm";

const DEFAULT_HOURS = 8;
const WHY: Record<string, MessageKey> = { saturated: "pred.set.saturated", fastest: "pred.set.fastest", largest: "pred.set.largest", few_steps: "pred.set.fewSteps", blind: "pred.set.blind", given: "pred.set.given" };

interface Props {
  options: PredictorOptions;
  params: PredictorParams;
  hours: number | null;
  onChange: (p: PredictorParams, extra?: { view?: ViewKey; hours?: number | null }) => void;
}

/** The other way round: from a network, some GPUs and the hours there are to the settings to train
 * with. The API chooses, comparing its own predictions. */
export function SettingsView({ options, params, hours, onChange }: Props) {
  const t = useT();
  const time = hours ?? DEFAULT_HOURS;
  // What the recommendation answers does not change the question.
  const asked: PredictorParams = { ...params, strategy: params.n_gpus > 1 ? "ddp" : "single", precision: "amp", batch: 1, epochs: 1 };
  const q = useQuery({
    queryKey: ["predictor-recommend", asked, time],
    queryFn: () => api.recommend(asked, time),
    placeholderData: keepPreviousData,
    refetchInterval: (s) => (s.state.data?.trust.running ? 4000 : false),
  });
  return (
    <>
      <PredictorForm open options={options} params={params} onChange={(p) => onChange(p)}>
        <NumberField label={t("pred.set.hours")} value={time} min={HOURS.min} max={HOURS.max} step={0.5} onCommit={(v) => onChange(params, { hours: v })} />
      </PredictorForm>
      {q.error && <Notice>{q.error.message}</Notice>}
      {q.isPending && <p className="text-ink-2">{t("pred.working")}</p>}
      {q.data && !q.error && <Settings r={q.data} model={params.model} onUse={(p) => onChange(p, { view: "estimate" })} />}
    </>
  );
}

function Settings({ r, model, onUse }: { r: RecommendView; model: string; onUse: (p: PredictorParams) => void }) {
  const t = useT();
  const p = r.params;
  if (!p) return <Notice>{t(r.n_gpus_available > 1 ? "pred.set.noneMany" : "pred.set.noneOne", { model: modelName(model), gb: r.gpu_vram_gb.toFixed(0) })}</Notice>;
  const where = p.n_gpus > 1 ? `${p.n_gpus} x ${p.gpu}` : p.gpu;
  const why = [
    WHY[r.reason ?? ""] ? t(WHY[r.reason ?? ""]!) : null,
    p.strategy !== "pipeline" && p.n_gpus < r.n_gpus_available ? t("pred.set.fewer", { n: r.n_gpus_available, used: p.n_gpus }) : null,
    p.strategy === "pipeline" ? t("pred.set.pipeline") : null,
  ].filter(Boolean);
  return (
    <>
      <div className="flex flex-col gap-3">
        <p className="m-0 max-w-[880px] text-base font-medium">
          {t(p.strategy === "ddp" ? "pred.set.leadShared" : "pred.set.lead", {
            model: modelName(p.model),
            where,
            strategy: p.strategy.replace("_", " "),
            precision: p.precision,
            batch: r.batch_per_gpu,
            total: p.batch,
          })}
        </p>
        <KpiStrip items={kpis(r, t)} label={t("pred.set.label")} />
        <div className="flex max-w-[880px] flex-col gap-1 text-ui text-ink-2">
          <p className="m-0">{why.join(" ")}</p>
          <p className="m-0">{trustLine(r.trust)}</p>
          <p className="m-0">{t("pred.set.quality")}</p>
        </div>
        <Button type="button" className="self-start" onClick={() => onUse(p)}>
          {t("pred.set.use")}
        </Button>
        {r.epochs_fit != null && r.epochs_fit !== p.epochs && <p className="m-0 text-xs text-ink-2">{t("pred.set.clipped", { n: p.epochs })}</p>}
        {!!r.notes?.length && <NoteList items={r.notes.map((text) => ({ level: "info" as const, text }))} />}
      </div>
      <Batches r={r} shared={p.strategy === "ddp"} />
    </>
  );
}

function kpis(r: RecommendView, t: ReturnType<typeof useT>): Kpi[] {
  return [
    { label: t(r.params!.strategy === "ddp" ? "pred.set.batch" : "pred.set.batchOne"), value: String(r.batch_per_gpu), note: r.params!.precision },
    { label: t("pred.kpi.epoch"), value: fmtSpan(r.epoch_s!), note: boundText(r.bottleneck!) },
    {
      label: t("pred.set.epochsIn", { hours: r.hours }),
      value: String(r.epochs_fit),
      note: r.epochs_safe != null && r.epochs_safe < r.epochs_fit! ? t("pred.set.safe", { n: r.epochs_safe }) : undefined,
    },
    { label: t("pred.kpi.memory"), value: fmtGb(r.vram_gb!), note: t("pred.kpi.fits", { gb: r.gpu_vram_gb.toFixed(0) }) },
  ];
}

/** Every batch that fits: what the choice was made from. */
function Batches({ r, shared }: { r: RecommendView; shared: boolean }) {
  const t = useT();
  const heads = [t(shared ? "pred.set.batch" : "pred.set.batchOne"), ...(shared ? [t("pred.set.batchAll")] : []), t("pred.kpi.epoch"), t("pred.set.epochsIn", { hours: r.hours }), t("pred.kpi.memory"), t("pred.set.energy")];
  return (
    <Block title={t("pred.set.table")} note={t("pred.set.tableNote")}>
      <div className="overflow-x-auto">
        <table className="w-full border-separate border-spacing-0 text-ui">
          <caption className="sr-only">{t("pred.set.table")}</caption>
          <thead>
            <tr>
              {heads.map((h, i) => (
                <th key={h} scope="col" className={cn(TH, i === 0 ? "pl-0" : "text-right", i === heads.length - 1 && "pr-0")}>
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {r.options?.map((o) => (
              <tr key={o.batch_per_gpu} className={cn("group hover:bg-surface-2", o.chosen && "font-semibold")} aria-current={o.chosen || undefined}>
                <th scope="row" className={cn(TD, "pl-0 text-left tabular-nums", !o.chosen && "font-normal")}>
                  {o.batch_per_gpu}
                  {o.chosen && <span className="ml-2 font-normal text-ink-2">{t("pred.set.chosen")}</span>}
                </th>
                {shared && <td className={cn(TD, "text-right tabular-nums")}>{o.batch}</td>}
                <td className={cn(TD, "text-right tabular-nums")}>{fmtSpan(o.epoch_s)}</td>
                <td className={cn(TD, "text-right tabular-nums")}>{o.epochs_fit}</td>
                <td className={cn(TD, "text-right tabular-nums")}>{fmtGb(o.vram_gb)}</td>
                <td className={cn(TD, "pr-0 text-right tabular-nums")}>{fmtWh(o.energy_epoch_wh)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Block>
  );
}
