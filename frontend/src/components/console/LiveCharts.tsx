import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { api, type RunLiveEstimate } from "../../lib/api";
import { fmtValue, lineOption, themeFor, type ChartTheme } from "../../lib/charts";
import { compareRows, type CompareRow, type ConsoleState } from "../../lib/console";
import { batchSeries, batchTable, epochLossTable, gpuSeries, hasPhases, hasValues, lrFmt, STEP_PARTS, stepPartsMs, stepSplit, type StepPart } from "../../lib/consoleCharts";
import { fmtInt } from "../../lib/format";
import { useTheme } from "../../lib/theme";
import { GPU_CHARTS, gpuHas, gpuTable } from "../../lib/training";
import { batchLines, gpuChart } from "../../lib/trainingCharts";
import { NO_VALUE } from "../../lib/utils";
import { ChartCard } from "../ChartCard";
import { EmptyState, NoteList, TD, TH, type Tone } from "../ui/primitives";

const HEIGHT = 220;
const GRID = "grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2";

const PART_LABEL: Record<StepPart, MessageKey> = {
  wait: "step.wait",
  prep: "step.prep",
  fwd: "step.fwd",
  bwd: "step.bwd",
  opt: "step.opt",
  other: "step.other",
};

/** One colour per part of the step, from the project's categorical series; the remainder is grey. */
export function stepColors(theme: ChartTheme): Record<StepPart, string> {
  const s = theme.series;
  return { wait: s[1] ?? theme.ink2, prep: s[5] ?? theme.ink2, fwd: s[0] ?? theme.accent, bwd: s[2] ?? theme.accent, opt: s[3] ?? theme.accent, other: theme.ruleStrong };
}

/** Where the step goes: the median split of the latest batches as one bar, and every batch stacked
 * below it. A run that predates the split keeps only the wait/step chart and says why. */
function StepBreakdown({ state, b }: { state: ConsoleState; b: ReturnType<typeof batchSeries> }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const synced = (state.header?.worldSize ?? 1) > 1;
  const label = (p: StepPart) => (p === "bwd" && synced ? t("step.bwdSync") : t(PART_LABEL[p]));
  const split = useMemo(() => stepSplit(b), [b]);
  const colors = useMemo(() => stepColors(theme), [theme]);
  const parts = useMemo(() => stepPartsMs(b), [b]);
  const option = useMemo(
    () =>
      batchLines(
        b.x,
        STEP_PARTS.map((p) => ({ name: p === "bwd" && synced ? t("step.bwdSync") : t(PART_LABEL[p]), color: colors[p], data: parts[p] })),
        theme,
        { stacked: true, showLegend: true, unit: "ms", fmt: (v) => `${v.toFixed(1)} ms` },
      ),
    [b.x, parts, colors, theme, synced, t],
  );
  if (!hasPhases(b) || !split) {
    return hasValues(b.step) ? <p className="m-0 text-ui text-ink-2 lg:col-span-2">{t("step.oldRun")}</p> : null;
  }
  const bar = (
    <div className="pt-3">
      <div role="img" aria-label={t("step.barLabel", { n: split.n })} className="flex h-7 w-full overflow-hidden rounded-sm">
        {split.parts.map((s) => (
          <div key={s.part} style={{ width: `${s.pct}%`, backgroundColor: colors[s.part] }} title={`${label(s.part)}: ${s.pct.toFixed(1)} %`} />
        ))}
      </div>
      <ul className="m-0 mt-2 flex list-none flex-wrap gap-x-4 gap-y-1 p-0 text-ui text-ink-2">
        {split.parts.map((s) => (
          <li key={s.part} className="flex items-center gap-1.5 tabular-nums">
            <span aria-hidden className="inline-block h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: colors[s.part] }} />
            <span className="text-ink">{label(s.part)}</span>
            {s.pct.toFixed(s.pct < 10 ? 1 : 0)} %, {s.ms.toFixed(s.ms < 10 ? 1 : 0)} ms
          </li>
        ))}
      </ul>
    </div>
  );
  return (
    <div className="lg:col-span-2">
      <ChartCard
        title={t("step.title")}
        note={t("step.note", { n: split.n })}
        option={option}
        label={t("step.title")}
        height={HEIGHT}
        header={bar}
        table={batchTable(
          b,
          STEP_PARTS.map((p) => ({ header: `${label(p)} (ms)`, values: parts[p], fmt: (v) => (v == null ? NO_VALUE : v.toFixed(2)) })),
        )}
      />
    </div>
  );
}

/** Loss, learning rate, images per second and the time of each step, from the ``batch`` events.
 * Without them (no ``--layers batch-monitor``), the loss of each finished epoch. ``rest`` leaves out
 * what the Pace view already draws from the CSV (speed and time per batch). */
export function LiveSignals({ state, rest = false }: { state: ConsoleState; rest?: boolean }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const b = useMemo(() => batchSeries(state.batches), [state.batches]);
  const charts = useMemo(() => {
    const ms = (v: number) => `${(v * 1000).toFixed(0)} ms`;
    return {
      loss: batchLines(
        b.x,
        [
          { name: t("console.batchLoss"), color: theme.train, data: b.loss },
          { name: t("console.runningLoss"), color: theme.accent, data: b.running },
        ],
        theme,
        { showLegend: true, fmt: (v) => v.toFixed(4) },
      ),
      lr: batchLines(b.x, [{ name: t("console.lr"), color: theme.accent, data: b.lr }], theme, { fmt: lrFmt as (v: number) => string, axisFmt: (v) => fmtValue(v) }),
      rate: batchLines(b.x, [{ name: t("pace.samplesPerS"), color: theme.accent, data: b.rate }], theme, { fmt: (v) => v.toFixed(1), unit: t("pace.unitSamples") }),
      time: batchLines(
        b.x,
        [
          { name: t("pace.step"), color: theme.accent, data: b.step },
          { name: t("pace.wait"), color: theme.series[1] ?? theme.ink2, data: b.wait },
        ],
        theme,
        { stacked: true, showLegend: true, unit: t("pace.unitSeconds"), fmt: ms },
      ),
    };
  }, [b, theme, t]);
  const epochLoss = useMemo(() => {
    const e = state.epochPace;
    return lineOption(
      e.map((x) => x.epoch),
      [
        { name: t("console.trainLoss"), color: theme.train, dashed: true, data: e.map((x) => x.trainLoss) },
        { name: t("console.valLoss"), color: theme.valLoss, data: e.map((x) => x.valLoss) },
      ],
      theme,
    );
  }, [state.epochPace, theme, t]);

  if (b.x.length === 0) {
    if (rest) return null;
    return (
      <div className="flex flex-col gap-4">
        {state.epochPace.length > 0 && (
          <div className={GRID}>
            <ChartCard title={t("console.lossPerEpoch")} option={epochLoss} label={t("console.lossPerEpoch")} height={HEIGHT} table={epochLossTable(state)} />
          </div>
        )}
        <EmptyState command="--layers batch-monitor">{t("console.noBatches")}</EmptyState>
      </div>
    );
  }
  const note = t("console.batchEvents", { n: fmtInt(state.batches.seen), shown: fmtInt(b.x.length) });
  return (
    <div className={GRID}>
      {(hasValues(b.loss) || hasValues(b.running)) && (
        <ChartCard
          title={t("console.lossPerBatch")}
          note={note}
          option={charts.loss}
          label={t("console.lossPerBatch")}
          height={HEIGHT}
          table={batchTable(b, [
            { header: t("console.batchLoss"), values: b.loss },
            { header: t("console.runningLoss"), values: b.running },
          ])}
        />
      )}
      {hasValues(b.lr) && (
        <ChartCard title={t("console.lr")} option={charts.lr} label={t("console.lrLabel")} height={HEIGHT} table={batchTable(b, [{ header: t("console.lr"), values: b.lr, fmt: lrFmt }])} />
      )}
      {!rest && hasValues(b.rate) && (
        <ChartCard
          title={t("pace.ratePerBatch")}
          note={state.header?.worldSize && state.header.worldSize > 1 ? t("console.perRank") : undefined}
          option={charts.rate}
          label={t("pace.ratePerBatchLabel")}
          height={HEIGHT}
          table={batchTable(b, [{ header: t("pace.samplesPerS"), values: b.rate, fmt: (v) => (v == null ? NO_VALUE : v.toFixed(1)) }])}
        />
      )}
      {!rest && (hasValues(b.step) || hasValues(b.wait)) && (
        <ChartCard
          title={t("pace.timePerBatch")}
          note={t("pace.timePerBatchNote")}
          option={charts.time}
          label={t("pace.timePerBatch")}
          height={HEIGHT}
          table={batchTable(b, [
            { header: t("pace.stepTime"), values: b.step },
            { header: t("pace.waitSeconds"), values: b.wait },
          ])}
        />
      )}
      <StepBreakdown state={state} b={b} />
    </div>
  );
}

/** The GPUs: what each one is doing now (while the run is followed live) and its history. */
export function LiveGpus({ state, live }: { state: ConsoleState; live: boolean }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const gpus = useMemo(() => gpuSeries(state.system, state.startTime), [state.system, state.startTime]);
  const charts = useMemo(() => GPU_CHARTS.filter((c) => gpuHas(gpus, c.field)).map((c) => ({ ...c, option: gpuChart(gpus, c.field, c.unit, theme) })), [gpus, theme]);
  if (!gpus.length) return <EmptyState>{t(state.end ? "console.noGpuEnded" : "console.noGpu")}</EmptyState>;
  return (
    <div className="flex flex-col gap-4">
      {/* The GPUs as they are now: once the run is over, the last sample would read as current. */}
      {live && !state.end && state.gpus.length > 0 && (
        <ul className="m-0 flex list-none flex-col gap-1 p-0 text-ui text-ink-2">
          {state.gpus.map((g, i) => (
            <li key={i} className="tabular-nums">
              <span className="text-ink">{state.gpus.length > 1 ? `GPU ${i} ${g.name}` : g.name}</span>{" "}
              {t("console.gpu", {
                util: g.util == null ? "-" : fmtInt(g.util),
                mem: g.memUsedMb == null ? "-" : fmtInt(g.memUsedMb / 1024, 1),
                total: g.memTotalMb == null ? "-" : fmtInt(g.memTotalMb / 1024, 1),
                power: g.powerW == null ? "-" : fmtInt(g.powerW),
                temp: g.tempC == null ? "-" : fmtInt(g.tempC),
              })}
            </li>
          ))}
        </ul>
      )}
      <div className={GRID}>
        {charts.map((c) => (
          <ChartCard key={c.field} title={t(c.title)} option={c.option} label={t("system.overTime", { title: t(c.title) })} height={HEIGHT} table={gpuTable(gpus, c.field, c.unit)} />
        ))}
      </div>
    </div>
  );
}

/** Strategies that split one model across GPUs: their measured peak is the fullest GPU's. */
const SPLIT = new Set(["model_parallel", "pipeline"]);

const ROW_LABEL: Record<CompareRow["kind"], MessageKey> = { epoch: "console.cmp.epoch", rate: "console.cmp.rate", memory: "console.cmp.memory" };

function fmtRow(kind: CompareRow["kind"], v: number | null): string {
  if (v == null) return NO_VALUE;
  if (kind === "epoch") return `${fmtInt(v, v < 100 ? 1 : 0)} s`;
  if (kind === "rate") return fmtInt(v, v < 100 ? 1 : 0);
  return `${fmtInt(v, 2)} GB`;
}

function fmtError(v: number | null): string {
  if (v == null) return NO_VALUE;
  const r = Math.round(v * 10) / 10;
  return `${r > 0 ? "+" : ""}${fmtInt(r, 1)} %`;
}

/** Where the measured value comes from, in words. */
function basisText(t: ReturnType<typeof useT>, r: CompareRow): string {
  if (r.basis === "none") return r.kind === "rate" ? t("console.cmp.afterBatches") : t("console.cmp.afterEpoch");
  if (r.basis === "batches") return t("console.cmp.lastBatches", { n: r.n });
  if (r.kind === "memory") return t("console.cmp.peakOf", { n: r.n });
  if (r.n > 2) return t("console.cmp.medianOf", { n: r.n - 1 });
  return r.n === 2 ? t("console.cmp.secondEpoch") : t("console.cmp.firstEpoch");
}

/** What the performance model predicted for this run's setup, next to what the run measures. */
export function LivePrediction({ runId, state }: { runId: string; state: ConsoleState }) {
  const t = useT();
  const q = useQuery({ queryKey: ["run-estimate", runId], queryFn: () => api.runEstimate(runId), staleTime: Infinity, retry: false });
  if (q.isPending) return <p className="m-0 text-ui text-ink-2">{t("console.cmp.loading")}</p>;
  if (q.isError) return <p className="m-0 text-ui text-ink-2">{t("console.cmp.failed")}</p>;
  const est: RunLiveEstimate = q.data;
  if (!est.available) return <EmptyState>{est.reason || t("console.cmp.none")}</EmptyState>;
  const rows = compareRows(state, { epochS: est.epoch_s ?? null, rate: est.train_samples_per_s ?? null, vramGb: est.vram_gb ?? null });
  const notes: { level: Tone; text: string }[] = [];
  if (est.bottleneck === "io") notes.push({ level: "warn", text: t("console.cmp.ioBound") });
  if (state.timeline.some((it) => it.kind === "inspect")) notes.push({ level: "info", text: t("console.cmp.inspection") });
  if ((state.header?.worldSize ?? 1) > 1) notes.push({ level: "info", text: t("console.cmp.perRank") });
  if (SPLIT.has(state.header?.mode ?? "")) notes.push({ level: "info", text: t("console.cmp.splitMemory") });
  notes.push({ level: "info", text: t(est.kind === "calibration" ? "console.cmp.inSample" : "console.cmp.outOfSample") });
  return (
    <div className="flex flex-col gap-4">
      <p className="m-0 text-ui text-ink-2">
        {t("console.cmp.setup", {
          gpu: est.gpu ?? NO_VALUE,
          n: est.n_gpus ?? 1,
          batch: est.batch_per_gpu ?? NO_VALUE,
          px: est.img_size ?? NO_VALUE,
          precision: est.precision ?? NO_VALUE,
        })}
      </p>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[560px] border-separate border-spacing-0 text-ui">
          <caption className="sr-only">{t("console.cmp.caption")}</caption>
          <thead>
            <tr>
              {(["console.cmp.what", "console.cmp.predicted", "console.cmp.measured", "console.cmp.diff"] as const).map((h) => (
                <th key={h} scope="col" className={TH}>
                  {t(h)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.kind}>
                <th scope="row" className={`${TD} text-left font-normal`}>
                  {t(ROW_LABEL[r.kind])}
                </th>
                <td className={`${TD} tabular-nums`}>{fmtRow(r.kind, r.predicted)}</td>
                <td className={`${TD} tabular-nums`}>
                  {fmtRow(r.kind, r.measured)}
                  <span className="block text-xs text-ink-2">{basisText(t, r)}</span>
                </td>
                <td className={`${TD} tabular-nums`}>{fmtError(r.errorPct)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <NoteList items={notes} />
      {est.throughput && <p className="m-0 text-ui text-ink-2">{t("console.cmp.throughput", { what: est.throughput })}</p>}
      {est.notes.length > 0 && (
        <details className="text-ui text-ink-2">
          <summary className="w-fit cursor-pointer py-1 hover:text-ink">{t("console.cmp.notes", { n: est.notes.length })}</summary>
          <ul className="m-0 mt-1 flex list-disc flex-col gap-1 pl-5">
            {est.notes.map((n, i) => (
              <li key={i}>{n}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
