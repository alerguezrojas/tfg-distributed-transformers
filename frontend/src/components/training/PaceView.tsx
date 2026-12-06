import { useMemo } from "react";
import { t, useT } from "../../i18n";
import type { TrainingPace } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { fmtInt } from "../../lib/format";
import { batchPaceTable, epochPaceTable, fmtShare, pickColumns } from "../../lib/training";
import { batchLines, epochBars, pacePerEpoch } from "../../lib/trainingCharts";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { KpiStrip, type Kpi } from "../overview/KpiStrip";
import { EmptyState, NoteList, type Tone } from "../ui/primitives";

// How the server's data-wait diagnosis reads as a note: only a real problem gets the warning icon.
const LEVEL: Record<string, Tone> = { bad: "warn", warn: "warn", ok: "info", none: "info" };

export function paceKpis(p: TrainingPace): Kpi[] {
  const k = p.kpis;
  const out: Kpi[] = [];
  const times = (p.epochs?.time_s ?? []).filter((v): v is number => v != null);
  if (times.length) {
    out.push({ label: t("pace.meanEpoch"), value: `${(times.reduce((a, b) => a + b, 0) / times.length).toFixed(1)} s`, note: t("pace.meanEpochNote", { n: times.length }) });
  }
  if (k.mean_samples_per_s != null) out.push({ label: t("pace.throughput"), value: fmtInt(k.mean_samples_per_s, k.mean_samples_per_s < 100 ? 1 : 0), note: t("pace.perSecond") });
  if (k.data_wait_frac != null) out.push({ label: t("pace.wait"), value: fmtShare(k.data_wait_frac), note: t("pace.waitNote") });
  if (k.median_step_ms != null) out.push({ label: t("pace.median"), value: `${k.median_step_ms.toFixed(0)} ms`, note: k.p95_step_ms != null ? t("pace.p95", { n: k.p95_step_ms.toFixed(0) }) : undefined });
  return out;
}

/** Pace: seconds and samples per second per epoch and, when the batch monitor was on, per batch. */
export function PaceView({ pace }: { pace: TrainingPace }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const e = pace.epochs;
  const b = pace.batches;
  const seconds = useMemo(() => pacePerEpoch(pace, "time_s", theme), [pace, theme]);
  const rate = useMemo(() => pacePerEpoch(pace, "samples_per_s", theme), [pace, theme]);
  const wait = useMemo(
    () => epochBars(e?.epochs ?? [], (e?.data_wait_frac ?? []).map((v) => (v == null ? null : v * 100)), t("pace.wait"), (v) => `${v.toFixed(1)}%`, theme, t("pace.waitAxis")),
    [e, theme, t],
  );
  const batchRate = useMemo(
    () => (b ? batchLines(b.progress, [{ name: t("pace.samplesPerS"), color: theme.accent, data: b.samples_per_s }], theme, { fmt: (v) => v.toFixed(1), unit: t("pace.unitSamples") }) : null),
    [b, theme, t],
  );
  const batchTime = useMemo(
    () =>
      b
        ? batchLines(
            b.progress,
            [
              { name: t("pace.step"), color: theme.accent, data: b.step_time_s },
              { name: t("pace.wait"), color: theme.series[1] ?? theme.ink2, data: b.data_time_s },
            ],
            theme,
            { stacked: true, showLegend: true, unit: t("pace.unitSeconds"), fmt: (v) => `${(v * 1000).toFixed(0)} ms` },
          )
        : null,
    [b, theme, t],
  );
  const kpis = paceKpis(pace);
  const has = (xs: (number | null)[] | undefined) => !!xs?.some((v) => v != null);
  const perEpoch = epochPaceTable(pace);
  const perBatch = batchPaceTable(pace);

  return (
    <div className="flex flex-col gap-4">
      {pace.diagnosis && <NoteList items={[{ level: LEVEL[pace.diagnosis.level] ?? "info", text: pace.diagnosis.text }]} />}
      {kpis.length > 0 && <KpiStrip items={kpis} label={t("pace.kpis")} />}
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
        {has(e?.time_s) && (
          <ChartCard title={t("pace.secondsPerEpoch")} option={seconds} label={t("pace.secondsPerEpoch")} height={240} table={pickColumns(perEpoch, [0, 1])} />
        )}
        {has(e?.samples_per_s) && (
          <ChartCard title={t("pace.ratePerEpoch")} option={rate} label={t("pace.ratePerEpochLabel")} height={240} table={pickColumns(perEpoch, [0, 2])} />
        )}
        {has(e?.data_wait_frac) && (
          <ChartCard title={t("pace.waitPerEpoch")} note={t("pace.waitShare")} option={wait} label={t("pace.waitPerEpochLabel")} height={240} table={pickColumns(perEpoch, [0, 3])} />
        )}
        {b && batchRate && (
          <ChartCard title={t("pace.ratePerBatch")} note={t("pace.events", { n: fmtInt(b.n_events) })} option={batchRate} label={t("pace.ratePerBatchLabel")} height={240} table={pickColumns(perBatch, [0, 1])} />
        )}
        {b && batchTime && (
          <ChartCard title={t("pace.timePerBatch")} note={t("pace.timePerBatchNote")} option={batchTime} label={t("pace.timePerBatch")} height={240} table={pickColumns(perBatch, [0, 2, 3])} />
        )}
      </div>
      {!b && pace.batch_hint && <EmptyState command="--layers batch-monitor">{pace.batch_hint}</EmptyState>}
      <HowToRead>
        {t("pace.how")}
      </HowToRead>
    </div>
  );
}
