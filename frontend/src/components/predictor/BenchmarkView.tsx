import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { t as tr, useT } from "../../i18n";
import { api, type BenchmarkItem, type BenchmarkView as Report } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { fmtInt } from "../../lib/format";
import { limitName } from "../../lib/predictor";
import { benchmarkRows, fmtLr, lrSweepOption, stepsOption, studyRows, throughputOption, traceNames, vramOption } from "../../lib/predictorCharts";
import { useTheme } from "../../lib/theme";
import { cn } from "../../lib/utils";
import { DownloadCsvButton, Legend } from "../compare/ChartPanel";
import { ChartCard } from "../ChartCard";
import { HowToRead, queryStatus } from "../inside/common";
import { KpiStrip, type Kpi } from "../overview/KpiStrip";
import { buttonClass, EmptyState, Select, TD, TH } from "../ui/primitives";
import { Block, Field, NumberField } from "./common";

/** The reports that the benchmarks wrote to logs/, launched from the web (Launch) or from the terminal:
 * what a machine measured, not predicted. */
export function BenchmarkView({ bench, onBench }: { bench: string | null; onBench: (id: string) => void }) {
  const t = useT();
  const list = useQuery({ queryKey: ["benchmarks"], queryFn: api.benchmarks });
  const items = list.data;
  if (!items) return queryStatus(list, t("pred.bm.what"));
  if (!items.length) {
    return (
      <div className="flex flex-col items-start gap-4">
        <EmptyState command="uv run paravit.py benchmark --model vit_base_patch16_224 --batch-sizes 32,64">{t("pred.bm.empty")}</EmptyState>
        <MeasureLink />
      </div>
    );
  }
  const id = items.some((i) => i.id === bench) ? bench! : items[0]!.id;
  return (
    <Block first title={t("pred.bm.reports")}>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <Field label={t("pred.bm.report")}>
          <Select aria-label={t("pred.bm.reportAria")} value={id} onChange={(e) => onBench(e.target.value)} className="max-w-xl">
            {items.map((i) => (
              <option key={i.id} value={i.id}>
                {label(i)}
              </option>
            ))}
          </Select>
        </Field>
        <MeasureLink />
      </div>
      <Report id={id} />
    </Block>
  );
}

/** Measuring is launching something on the GPU: it is done in Launch, with the rest. */
function MeasureLink() {
  const t = useT();
  return (
    <Link to="/launch?view=benchmark" className={buttonClass()}>
      {t("bench.title")}
    </Link>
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
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-3">
        <p className="m-0 max-w-3xl text-base font-medium">{r.sentence}</p>
        <KpiStrip items={benchmarkKpis(r)} label={t("pred.bm.summary")} />
      </div>

      {viable && (
        <Block title={t("pred.bm.byBatch")} note={t("pred.bm.byBatchNote")}>
          {legend.length > 1 && <Legend items={legend} />}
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
          <div className="overflow-x-auto">
            <table className="w-full border-separate border-spacing-0 text-ui">
              <caption className="sr-only">{t("pred.bm.ddpCaption")}</caption>
              <thead>
                <tr>
                  {[t("pred.bm.hGpus"), t("pred.bm.hGlobal"), t("pred.bm.hSpeedup"), t("pred.bm.hEff"), t("pred.bm.hLimit"), t("pred.bm.hEpoch"), t("pred.bm.hTotal")].map((h, i) => (
                    <th key={h} scope="col" className={cn(TH, i === 0 && "pl-0", i > 0 && i !== 4 && "text-right", i === 6 && "pr-0")}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {r.ddp.map((d) => (
                  <tr key={d.n_gpus} className="group hover:bg-surface-2">
                    <td className={cn(TD, "pl-0 tabular-nums")}>{d.n_gpus}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>{d.global_batch ?? "-"}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>{d.speedup != null ? `${d.speedup.toFixed(2)}x` : "-"}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>{d.efficiency_pct != null ? `${Math.round(d.efficiency_pct)} %` : "-"}</td>
                    <td className={TD}>{limitName(d.bottleneck) || "-"}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>{d.train_epoch_min?.toFixed(1) ?? "-"}</td>
                    <td className={cn(TD, "pr-0 text-right tabular-nums")}>{d.total_h?.toFixed(2) ?? "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Block>
      )}

      {r.study && <Study s={r.study} />}

      <Block title={t("pred.bm.timeCost")} note={t("pred.bm.timeCostNote")}>
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
          <div className="w-36">
            <NumberField label={t("pred.bm.epochs")} value={epochs} min={1} max={1000} onCommit={(v) => v != null && onEpochs(v)} />
          </div>
          {r.gpu_hours != null && (
            <p className="m-0 pb-2 text-base">
              <span className="font-semibold">{r.gpu_hours.toFixed(1)} h</span> <span className="text-ink-2">{t("pred.bm.onGpu", { n: r.epochs })}</span>
            </p>
          )}
        </div>
      </Block>

      <Block title={t("pred.bm.every")}>
        <details>
          <summary className="w-fit cursor-pointer text-ui font-medium hover:underline">{t("pred.bm.system")}</summary>
          <div className="flex flex-col gap-3 pt-3">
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

/** The short training that ``--convergence-study`` adds: what it measured, without the F1 that the
 * terminal report works out from those few steps. */
function Study({ s }: { s: NonNullable<Report["study"]> }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const lr = (v: number | null) => (v ? fmtLr(v) : "-");
  return (
    <Block title={t("pred.bm.study")} note={t("pred.bm.study.note")}>
      {!s.pretrained && <p className="m-0 mb-3 max-w-3xl text-ui text-ink-2">{t("pred.bm.study.random")}</p>}
      {s.lr_curve.length > 0 && (
        <KpiStrip
          label={t("pred.bm.study")}
          items={[
            { label: t("pred.bm.study.suggested"), value: lr(s.suggested_lr), note: t(s.suggested_lr ? "pred.bm.study.suggestedNote" : "pred.bm.study.never") },
            { label: t("pred.bm.study.min"), value: lr(s.min_loss_lr) },
            { label: t("pred.bm.study.diverged"), value: lr(s.diverged_lr), note: s.diverged_lr ? undefined : t("pred.bm.study.stable") },
            ...(s.noise_images
              ? [{ label: t("pred.bm.study.batch"), value: s.suggested_batch ? String(s.suggested_batch) : "-", note: s.suggested_batch ? t("pred.bm.study.batchNote") : t("pred.bm.study.batchNone", { n: fmtInt(s.noise_images) }) }]
              : []),
          ]}
        />
      )}
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
        {s.lr_curve.length > 0 && (
          <ChartCard title={t("pred.bm.study.sweep")} option={lrSweepOption(s, theme)} label={t("pred.bm.study.sweepLabel")} table={studyRows(s.lr_curve, "Learning rate", fmtLr)} height={280} />
        )}
        {s.steps.length > 0 && (
          <ChartCard title={t("pred.bm.study.steps")} option={stepsOption(s, theme)} label={t("pred.bm.study.stepsLabel")} table={studyRows(s.steps, t("pred.bm.study.step"), String)} height={280} />
        )}
      </div>
    </Block>
  );
}
