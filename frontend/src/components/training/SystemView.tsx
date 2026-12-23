import { useMemo } from "react";
import { t, useT } from "../../i18n";
import type { TrainingSystem } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { fmtInt } from "../../lib/format";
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
import { EmptyState, TD, TH } from "../ui/primitives";

const n0 = (v: number | null | undefined) => (v == null ? NO_VALUE : fmtInt(Math.round(v)));

export function systemKpis(s: TrainingSystem): Kpi[] {
  const out: Kpi[] = [];
  const utils = s.summary.map((g) => g.util_mean_pct).filter((v): v is number => v != null);
  if (utils.length) out.push({ label: t("system.util"), value: `${n0(utils.reduce((a, b) => a + b, 0) / utils.length)}%` });
  const peaks = s.summary.map((g) => g.mem_peak_mb).filter((v): v is number => v != null);
  if (peaks.length) {
    const total = s.gpus.find((g) => g.mem_total_mb != null)?.mem_total_mb;
    out.push({ label: t("system.peakMem"), value: `${n0(Math.max(...peaks))} MB`, note: total != null ? t("system.ofTotal", { n: n0(total) }) : undefined });
  }
  if (s.mean_total_power_w != null) out.push({ label: s.gpus.length > 1 ? t("system.powerAll") : t("system.power"), value: `${n0(s.mean_total_power_w)} W` });
  if (s.total_energy_wh != null) out.push({ label: t("system.energy"), value: fmtEnergyWh(s.total_energy_wh), note: t((s.unsampled_s ?? 0) > 0 ? "system.energyNoteGaps" : "system.energyNote", { span: fmtClock(s.unsampled_s ?? 0) }) });
  return out;
}

/** System: GPU load, memory and power over the run (from the ``system`` events) and the host. */
export function SystemView({ system }: { system: TrainingSystem }) {
  const t = useT();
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
        ? HOST_CHARTS.filter((c) => host[c.field].some((v) => v != null)).map((c) => {
            const unit = c.unitKey ? t(c.unitKey) : c.unit;
            return { ...c, unit, option: hostChart(host, c.field, unit, theme) };
          })
        : [],
    [host, theme, t],
  );
  const kpis = systemKpis(system);
  const span = gpus[0]?.t_s.at(-1) ?? host?.t_s.at(-1);

  return (
    <div className="flex flex-col gap-4">
      {gpus.length === 0 && <EmptyState>{t("system.noGpu")}</EmptyState>}
      {kpis.length > 0 && <KpiStrip items={kpis} label={t("system.kpis")} />}
      <p className="m-0 text-ui text-ink-2">
        {span != null
          ? t("system.samples", { n: fmtInt(system.n_samples), span: fmtClock(span) })
          : t("system.samplesOnly", { n: fmtInt(system.n_samples) })}
        {system.thinned && ` ${t("system.thinned")}`}
        {(system.unsampled_s ?? 0) > 0 && ` ${t("system.gaps", { span: fmtClock(system.unsampled_s ?? 0) })}`}
      </p>
      {gpus.length > 0 && <GpuTable system={system} />}
      {gpuOptions.length > 0 && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
          {gpuOptions.map((c) => (
            <ChartCard key={c.field} title={t(c.title)} option={c.option} label={t("system.overTime", { title: t(c.title) })} height={240} table={gpuTable(gpus, c.field as GpuField, c.unit)} />
          ))}
        </div>
      )}
      {host && hostOptions.length > 0 && (
        <>
          <h3 className="m-0 mt-4 text-base font-semibold">{t("system.host")}</h3>
          <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
            {hostOptions.map((c) => (
              <ChartCard key={c.field} title={t(c.title)} option={c.option} label={t("system.overTime", { title: t(c.title) })} height={240} table={hostTable(host, c.field as HostField, c.unit)} />
            ))}
          </div>
        </>
      )}
      <HowToRead>
        {t("system.how")}
      </HowToRead>
    </div>
  );
}

const g1 = (v: number | null | undefined) => (v == null ? NO_VALUE : v.toFixed(1));

function GpuTable({ system }: { system: TrainingSystem }) {
  const t = useT();
  return (
    <div className="panel overflow-x-auto">
      <table className="w-full min-w-[720px] border-separate border-spacing-0 text-ui">
        <caption className="sr-only">{t("system.caption")}</caption>
        <thead>
          <tr>
            {(["system.colGpu", "system.colName", "system.colUtil", "system.colMem", "system.colPower", "system.colTemp", "system.colEnergy"] as const).map((h) => (
              <th key={h} scope="col" className={TH}>
                {t(h)}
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
    </div>
  );
}
