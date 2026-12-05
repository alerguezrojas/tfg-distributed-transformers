import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { api, type BenchmarkItem, type BenchmarkView as Report } from "../../lib/api";
import { themeFor } from "../../lib/charts";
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
  const list = useQuery({ queryKey: ["benchmarks"], queryFn: api.benchmarks });
  const items = list.data;
  if (!items) return queryStatus(list, "the benchmark reports");
  if (!items.length) {
    return <EmptyState command="uv run paravit.py benchmark --model vit_base_patch16_224 --batch-sizes 32,64">There are no benchmark reports in logs/ yet. Make one on the machine you want to measure.</EmptyState>;
  }
  const id = items.some((i) => i.id === bench) ? bench! : items[0]!.id;
  return (
    <div className="flex flex-col gap-8">
      <Field label="Report">
        <Select aria-label="Benchmark report" value={id} onChange={(e) => onBench(e.target.value)} className="max-w-xl">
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
  const bound = r.bound === "io" ? "I/O-bound" : r.bound === "compute" ? "Compute-bound" : "-";
  return [
    { label: "GPU", value: r.gpu, note: r.vram_gb != null ? `${r.vram_gb} GB` : undefined },
    { label: "Best throughput", value: r.best_img_s ? `${r.best_img_s.toFixed(0)} img/s` : "-", note: "training, one GPU" },
    { label: "Fastest epoch", value: r.fastest_epoch_min ? `${r.fastest_epoch_min.toFixed(1)} min` : "-", note: "training plus validation" },
    { label: "Largest batch", value: r.max_batch ? String(r.max_batch) : "-", note: bound === "-" ? "that fits in memory" : `that fits, ${bound.toLowerCase()}` },
  ];
}

function Report({ id }: { id: string }) {
  const [epochs, setEpochs] = useState(30);
  const q = useQuery({ queryKey: ["benchmark", id, epochs], queryFn: () => api.benchmark(id, epochs), placeholderData: keepPreviousData });
  return queryStatus(q, "the report") ?? (q.data && <Body r={q.data} epochs={epochs} onEpochs={setEpochs} />);
}

function Body({ r, epochs, onEpochs }: { r: Report; epochs: number; onEpochs: (n: number) => void }) {
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const table = useMemo(() => benchmarkRows(r), [r]);
  const legend = traceNames(r).map((t) => ({ name: `trace ${t.name}`, color: theme.series[t.index % theme.series.length]! }));
  const viable = r.rows.some((x) => !x.oom);
  return (
    <div className="flex flex-col gap-10">
      <div className="flex flex-col gap-3">
        <p className="m-0 max-w-3xl text-[clamp(18px,2vw,22px)] leading-[1.4]">{r.sentence}</p>
        <KpiStrip items={benchmarkKpis(r)} label="Benchmark summary" />
      </div>

      {viable && (
        <Block title="By batch size" note="Measured on one GPU with synthetic batches. Batches that ran out of memory are left out.">
          <Legend items={legend} />
          <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
            <ChartCard title="Training throughput" option={throughputOption(r, theme)} label="Training images per second by batch size" table={{ header: table.header, rows: table.rows }} height={280} />
            <ChartCard title="Peak memory" note={r.free_vram_gb ? `${r.free_vram_gb} GB free on the card` : undefined} option={vramOption(r, theme)} label="Peak memory by batch size" table={{ header: table.header, rows: table.rows }} height={280} />
          </div>
        </Block>
      )}

      {r.precision && (
        <Block title="Tensor cores" note="The same model in fp32 and in mixed precision, measured.">
          <KpiStrip
            label="Precision comparison"
            items={[
              { label: "fp32", value: `${r.precision.fp32_img_s.toFixed(0)} img/s`, note: "CUDA cores" },
              { label: r.precision.tc_precision, value: `${r.precision.tc_img_s.toFixed(0)} img/s`, note: "Tensor cores" },
              { label: "Speedup", value: `${r.precision.speedup.toFixed(2)}x` },
            ]}
          />
        </Block>
      )}

      {r.ddp.length > 0 && (
        <Block title="Distributed scaling" note="The report's own prediction for data parallelism from the measured single-GPU speed. The disk is shared, so efficiency drops once it dominates.">
          <Panel className="overflow-auto">
            <table className="w-full border-separate border-spacing-0 text-ui">
              <caption className="sr-only">Predicted data-parallel scaling in the report</caption>
              <thead>
                <tr>
                  {["GPUs", "Global batch", "Speedup", "Efficiency", "Limit", "Epoch (min)", "Total (h)"].map((h, i) => (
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
                    <td className={TD}>{d.bottleneck || "-"}</td>
                    <td className={cn(TD, "text-right tabular-nums")}>{d.train_epoch_min?.toFixed(1) ?? "-"}</td>
                    <td className={cn(TD, "pr-6 text-right tabular-nums")}>{d.total_h?.toFixed(2) ?? "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
        </Block>
      )}

      <Block title="Time and cost" note="From the fastest batch of the report.">
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
          <div className="w-36">
            <NumberField label="Epochs" value={epochs} min={1} max={1000} onCommit={(v) => v != null && onEpochs(v)} />
          </div>
          {r.gpu_hours != null && (
            <p className="m-0 pb-2 text-base">
              <span className="font-semibold text-accent">{r.gpu_hours.toFixed(1)} h</span> <span className="text-ink-2">on this GPU for {r.epochs} epochs</span>
            </p>
          )}
        </div>
        {r.cost.length > 0 && (
          <Panel className="overflow-auto">
            <table className="w-full border-separate border-spacing-0 text-ui">
              <caption className="sr-only">Cloud cost of the report's job</caption>
              <thead>
                <tr>
                  {["Provider", "GPU", "Price per hour", "Cost"].map((h, i) => (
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

      <Block title="Every measurement">
        <details className="rounded-surface bg-surface">
          <summary className="flex min-h-[52px] cursor-pointer items-center px-6 py-3 text-ui font-medium hover:text-accent">System and table</summary>
          <div className="flex flex-col gap-3 px-6 pb-5">
            {r.details.map((d) => (
              <p key={d} className="m-0 text-ui text-ink-2">
                {d}
              </p>
            ))}
            <div className="overflow-auto">
              <table className="w-full border-separate border-spacing-0 text-ui">
                <caption className="sr-only">Every row of the report</caption>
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

      <HowToRead>This is what the machine did, not a prediction. A bar that is missing for a batch size ran out of memory. Trace is how much the training was instrumented: off costs nothing, deep costs the most.</HowToRead>
    </div>
  );
}
