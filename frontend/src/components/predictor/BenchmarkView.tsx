import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { t as tr, useT } from "../../i18n";
import { api, type BenchmarkItem, type BenchmarkView as Report } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { limitName } from "../../lib/predictor";
import { benchmarkRows, throughputOption, traceNames, vramOption } from "../../lib/predictorCharts";
import { useTheme } from "../../lib/theme";
import { cn } from "../../lib/utils";
import { DownloadCsvButton, Legend } from "../compare/ChartPanel";
import { ChartCard } from "../ChartCard";
import { HowToRead, queryStatus } from "../inside/common";
import { KpiStrip, type Kpi } from "../overview/KpiStrip";
import { EmptyState, Panel, Select, TD, TH } from "../ui/primitives";
import { Block, Field, NumberField } from "./common";

/** The reports `paravit benchmark` wrote to logs/: what the machine measured, not predicted. */
export function BenchmarkView({ bench, onBench }: { bench: string | null; onBench: (id: string) => void }) {
  const t = useT();
  const list = useQuery({ queryKey: ["benchmarks"], queryFn: api.benchmarks });
  const items = list.data;
  if (!items) return queryStatus(list, t("pred.bm.what"));
  if (!items.length) {
    return <EmptyState command="uv run paravit.py benchmark --model vit_base_patch16_224 --batch-sizes 32,64">{t("pred.bm.empty")}</EmptyState>;
  }
  const id = items.some((i) => i.id === bench) ? bench! : items[0]!.id;
  return (
    <div className="flex flex-col gap-8">
      <Field label={t("pred.bm.report")}>
        <Select aria-label={t("pred.bm.reportAria")} value={id} onChange={(e) => onBench(e.target.value)} className="max-w-xl">
          {items.map((i) => (
            <option key={i.id} value={i.id}>
              {label(i)}
            </option>
          ))}
        </Select>
      </Field>
      <Report id={id} />
    </div>
  );
}

const label = (i: BenchmarkItem) => `${i.label} (${i.env})`;

export function benchmarkKpis(r: Report): Kpi[] {
  const bound = r.bound === "io" ? tr("pred.bm.ioBound") : r.bound === "compute" ? tr("pred.bm.computeBound") : "-";
  return [
    { label: "GPU", value: r.gpu, note: r.vram_gb != null ? `${r.vram_gb} GB` : undefined },
    { label: tr("pred.bm.best"), value: r.best_img_s ? `${r.best_img_s.toFixed(0)} img/s` : "-", note: tr("pred.bm.bestNote") },
    { label: tr("pred.bm.fastest"), value: r.fastest_epoch_min ? `${r.fastest_epoch_min.toFixed(1)} min` : "-", note: tr("pred.bm.fastestNote") },
    { label: tr("pred.bm.largest"), value: r.max_batch ? String(r.max_batch) : "-", note: bound === "-" ? tr("pred.bm.fitsMem") : tr("pred.bm.fitsBound", { bound: bound.toLowerCase() }) },
  ];
}

function Report({ id }: { id: string }) {
  const t = useT();
  const [epochs, setEpochs] = useState(30);
  const q = useQuery({ queryKey: ["benchmark", id, epochs], queryFn: () => api.benchmark(id, epochs), placeholderData: keepPreviousData });
  return queryStatus(q, t("pred.bm.whatOne")) ?? (q.data && <Body r={q.data} epochs={epochs} onEpochs={setEpochs} />);
}

function Body({ r, epochs, onEpochs }: { r: Report; epochs: number; onEpochs: (n: number) => void }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const table = useMemo(() => benchmarkRows(r), [r]);
  const legend = traceNames(r).map((tn) => ({ name: t("pred.bm.trace", { name: tn.name }), color: theme.series[tn.index % theme.series.length]! }));
  const viable = r.rows.some((x) => !x.oom);
  return (
    <div className="flex flex-col gap-10">
      <div className="flex flex-col gap-3">
        <p className="m-0 max-w-3xl text-[clamp(18px,2vw,22px)] leading-[1.4]">{r.sentence}</p>
        <KpiStrip items={benchmarkKpis(r)} label={t("pred.bm.summary")} />
      </div>

      {viable && (
        <Block title={t("pred.bm.byBatch")} note={t("pred.bm.byBatchNote")}>
          <Legend items={legend} />
          <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
            <ChartCard title={t("pred.bm.throughput")} option={throughputOption(r, theme)} label={t("pred.bm.throughputLabel")} table={{ header: table.header, rows: table.rows }} height={280} />
            <ChartCard title={t("pred.bm.peak")} note={r.free_vram_gb ? t("pred.bm.freeNote", { gb: r.free_vram_gb }) : undefined} option={vramOption(r, theme)} label={t("pred.bm.peakLabel")} table={{ header: table.header, rows: table.rows }} height={280} />
          </div>
        </Block>
      )}

      {r.precision && (
        <Block title={t("pred.bm.tensor")} note={t("pred.bm.tensorNote")}>
          <KpiStrip
            label={t("pred.bm.precisionCmp")}
            items={[
              { label: "fp32", value: `${r.precision.fp32_img_s.toFixed(0)} img/s`, note: t("pred.bm.cuda") },
              { label: r.precision.tc_precision, value: `${r.precision.tc_img_s.toFixed(0)} img/s`, note: t("pred.bm.tc") },
              { label: t("pred.bm.speedup"), value: `${r.precision.speedup.toFixed(2)}x` },
            ]}
          />
        </Block>
      )}

      {r.ddp.length > 0 && (
        <Block title={t("pred.bm.ddp")} note={t("pred.bm.ddpNote")}>
          <Panel className="overflow-auto">
            <table className="w-full border-separate border-spacing-0 text-ui">
              <caption className="sr-only">{t("pred.bm.ddpCaption")}</caption>
              <thead>
                <tr>
                  {[t("pred.bm.hGpus"), t("pred.bm.hGlobal"), t("pred.bm.hSpeedup"), t("pred.bm.hEff"), t("pred.bm.hLimit"), t("pred.bm.hEpoch"), t("pred.bm.hTotal")].map((h, i) => (
                    <th key={h} scope="col" className={cn(TH, i === 0 && "pl-6", i > 0 && i !== 4 && "text-right", i === 6 && "pr-6")}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {r.ddp.map((d) => (
                  <tr key={d.n_gpus} className="group hover:bg-surface-2">
                    <td className={cn(TD, "pl-6 tabular-nums")}>{d.n_gpus}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>{d.global_batch ?? "-"}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>{d.speedup != null ? `${d.speedup.toFixed(2)}x` : "-"}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>{d.efficiency_pct != null ? `${Math.round(d.efficiency_pct)} %` : "-"}</td>
                    <td className={TD}>{limitName(d.bottleneck) || "-"}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>{d.train_epoch_min?.toFixed(1) ?? "-"}</td>
                    <td className={cn(TD, "pr-6 text-right tabular-nums")}>{d.total_h?.toFixed(2) ?? "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
        </Block>
      )}

      <Block title={t("pred.bm.timeCost")} note={t("pred.bm.timeCostNote")}>
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
          <div className="w-36">
            <NumberField label={t("pred.bm.epochs")} value={epochs} min={1} max={1000} onCommit={(v) => v != null && onEpochs(v)} />
          </div>
          {r.gpu_hours != null && (
            <p className="m-0 pb-2 text-base">
              <span className="font-semibold text-accent">{r.gpu_hours.toFixed(1)} h</span> <span className="text-ink-2">{t("pred.bm.onGpu", { n: r.epochs })}</span>
            </p>
          )}
        </div>
        {r.cost.length > 0 && (
          <Panel className="overflow-auto">
            <table className="w-full border-separate border-spacing-0 text-ui">
              <caption className="sr-only">{t("pred.bm.costCaption")}</caption>
              <thead>
                <tr>
                  {[t("pred.cost.provider"), t("pred.cost.gpu"), t("pred.cost.price"), t("pred.cost.cost")].map((h, i) => (
                    <th key={h} scope="col" className={cn(TH, i === 0 && "pl-6", i > 1 && "text-right", i === 3 && "pr-6")}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {r.cost.map((c) => (
                  <tr key={`${c.provider}|${c.gpu}`} className="group hover:bg-surface-2">
                    <td className={cn(TD, "pl-6")}>{c.provider}</td>
                    <td className={TD}>{c.gpu}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>${c.usd_per_hour.toFixed(2)}</td>
                    <td className={cn(TD, "pr-6 text-right font-semibold tabular-nums")}>${c.cost_usd.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
        )}
      </Block>

      <Block title={t("pred.bm.every")}>
        <details className="rounded-surface bg-surface">
          <summary className="flex min-h-[52px] cursor-pointer items-center px-6 py-3 text-ui font-medium hover:text-accent">{t("pred.bm.system")}</summary>
          <div className="flex flex-col gap-3 px-6 pb-5">
            {r.details.map((d) => (
              <p key={d} className="m-0 text-ui text-ink-2">
                {d}
              </p>
            ))}
            <div className="overflow-auto">
              <table className="w-full border-separate border-spacing-0 text-ui">
                <caption className="sr-only">{t("pred.bm.rowsCaption")}</caption>
                <thead>
                  <tr>
                    {table.header.map((h, i) => (
                      <th key={h} scope="col" className={cn(TH, i > 1 && "text-right")}>
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {table.rows.map((row, ri) => (
                    <tr key={ri} className="group hover:bg-surface-2">
                      {row.map((c, i) => (
                        <td key={i} className={cn(TD, i > 1 && "text-right tabular-nums")}>
                          {c}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div>
              <DownloadCsvButton filename={`${r.id}.csv`} data={table} />
            </div>
          </div>
        </details>
      </Block>

      <HowToRead>{t("pred.bm.howto")}</HowToRead>
    </div>
  );
}
