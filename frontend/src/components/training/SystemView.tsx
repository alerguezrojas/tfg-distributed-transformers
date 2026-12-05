import { useMemo } from "react";
import type { TrainingSystem } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import {
  GPU_CHARTS,
  HOST_CHARTS,
  fmtClock,
  fmtEnergyWh,
  gpuHas,
  gpuTable,
  hostTable,
  type GpuField,
  type HostField,
} from "../../lib/training";
import { gpuChart, hostChart } from "../../lib/trainingCharts";
import { useTheme } from "../../lib/theme";
import { NO_VALUE } from "../../lib/utils";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { KpiStrip, type Kpi } from "../overview/KpiStrip";
import { EmptyState, Panel, TD, TH } from "../ui/primitives";

const n0 = (v: number | null | undefined) => (v == null ? NO_VALUE : Math.round(v).toLocaleString("en-GB"));

export function systemKpis(s: TrainingSystem): Kpi[] {
  const out: Kpi[] = [];
  const utils = s.summary.map((g) => g.util_mean_pct).filter((v): v is number => v != null);
  if (utils.length) out.push({ label: "Mean GPU utilisation", value: `${n0(utils.reduce((a, b) => a + b, 0) / utils.length)}%` });
  const peaks = s.summary.map((g) => g.mem_peak_mb).filter((v): v is number => v != null);
  if (peaks.length) {
    const total = s.gpus.find((g) => g.mem_total_mb != null)?.mem_total_mb;
    out.push({ label: "Peak GPU memory", value: `${n0(Math.max(...peaks))} MB`, note: total != null ? `of ${n0(total)} MB` : undefined });
  }
  if (s.mean_total_power_w != null) out.push({ label: s.gpus.length > 1 ? "Mean power, all GPUs" : "Mean power", value: `${n0(s.mean_total_power_w)} W` });
  if (s.total_energy_wh != null) out.push({ label: "Whole-run energy", value: fmtEnergyWh(s.total_energy_wh), note: "from sampled power, setup included" });
  return out;
}

/** System: GPU load, memory and power over the run (from the ``system`` events) and the host. */
export function SystemView({ system }: { system: TrainingSystem }) {
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const gpus = system.gpus;
  const host = system.host;
  const gpuOptions = useMemo(
    () => GPU_CHARTS.filter((c) => gpuHas(gpus, c.field)).map((c) => ({ ...c, option: gpuChart(gpus, c.field, c.unit, theme) })),
    [gpus, theme],
  );
  const hostOptions = useMemo(
    () =>
      host
        ? HOST_CHARTS.filter((c) => host[c.field].some((v) => v != null)).map((c) => ({ ...c, option: hostChart(host, c.field, c.unit, theme) }))
        : [],
    [host, theme],
  );
  const kpis = systemKpis(system);
  const span = gpus[0]?.t_s.at(-1) ?? host?.t_s.at(-1);

  return (
    <div className="flex flex-col gap-4">
      {gpus.length === 0 && <EmptyState>No GPU readings in this run (NVML was not available). Only the CPU and memory of the machine are shown.</EmptyState>}
      {kpis.length > 0 && <KpiStrip items={kpis} label="System load of the run" />}
      <p className="m-0 text-ui text-ink-2">
        {system.n_samples.toLocaleString("en-GB")} samples{span != null && ` over ${fmtClock(span)}`}.
        {system.thinned && " The charts show an evenly spaced subset; the figures above use every sample."}
      </p>
      {gpus.length > 0 && <GpuTable system={system} />}
      {gpuOptions.length > 0 && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
          {gpuOptions.map((c) => (
            <ChartCard key={c.field} title={c.title} option={c.option} label={`${c.title} over time`} height={240} table={gpuTable(gpus, c.field as GpuField, c.unit)} />
          ))}
        </div>
      )}
      {host && hostOptions.length > 0 && (
        <>
          <h3 className="m-0 mt-4 text-base font-semibold">Host machine</h3>
          <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
            {hostOptions.map((c) => (
              <ChartCard key={c.field} title={c.title} option={c.option} label={`${c.title} over time`} height={240} table={hostTable(host, c.field as HostField, c.unit)} />
            ))}
          </div>
        </>
      )}
      <HowToRead>
        A GPU that sits well under full utilisation while the DataLoader waits is starved of data; memory close to its
        total leaves no room for a bigger batch. Whole-run energy is the integral of the sampled power from start to end,
        so it includes setup, inspection and checkpoints. It is higher than the GPU energy on the Overview, which the
        trainer meters only while the epochs train and evaluate.
      </HowToRead>
    </div>
  );
}

const g1 = (v: number | null | undefined) => (v == null ? NO_VALUE : v.toFixed(1));

function GpuTable({ system }: { system: TrainingSystem }) {
  return (
    <Panel className="overflow-x-auto">
      <table className="w-full min-w-[720px] border-separate border-spacing-0 text-ui">
        <caption className="sr-only">Summary per GPU</caption>
        <thead>
          <tr>
            {["GPU", "Name", "Utilisation mean / peak (%)", "Memory mean / peak (MB)", "Power mean / peak (W)", "Peak temp (°C)", "Energy (Wh)"].map((h) => (
              <th key={h} scope="col" className={TH}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {system.summary.map((g) => (
            <tr key={g.index} className="group">
              <td className={TD}>{g.index}</td>
              <td className={TD}>{g.name}</td>
              <td className={TD}>{g1(g.util_mean_pct)} / {g1(g.util_peak_pct)}</td>
              <td className={TD}>{n0(g.mem_mean_mb)} / {n0(g.mem_peak_mb)}</td>
              <td className={TD}>{g1(g.power_mean_w)} / {g1(g.power_peak_w)}</td>
              <td className={TD}>{g1(g.temp_peak_c)}</td>
              <td className={TD}>{g.energy_wh == null ? NO_VALUE : g.energy_wh.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}
