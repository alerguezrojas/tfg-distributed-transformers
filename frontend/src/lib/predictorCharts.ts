// Chart options and table twins of the Predictor page. Like charts.ts they only build data: the
// drawing is ECharts' (EChart.tsx) and the colours come from the theme tokens.
import type { EChartsCoreOption } from "echarts/core";
import type { BenchmarkView, PredictorScalingView, QualityView, RunPredictionRow } from "./api";
import { axisLabel, axisLine, axisName, esc, gridLines, SANS, tooltipStyle, type ChartTheme } from "./charts";
import type { TableData } from "../components/ValueTable";
import { t as msg } from "../i18n";
import { fmtError, fmtSpan, limitName } from "./predictor";

const quiet = { axisLine: { show: false }, axisTick: { show: false } };

function base(t: ChartTheme, grid: Record<string, unknown>) {
  return { animation: false, textStyle: { fontFamily: SANS, color: t.ink2 }, grid, legend: { show: false } };
}

// -- Expected quality ------------------------------------------------------------------------------

/** The prior's validation F1 with its band, and the training F1 dotted. */
export function priorOption(q: QualityView, t: ChartTheme): EChartsCoreOption {
  const val = q.curve.map((p) => [p.epoch, p.val_f1] as [number, number]);
  const lower = q.curve.map((p) => [p.epoch, Math.max(0, p.val_f1 - q.band)] as [number, number]);
  const width = q.curve.map((p) => [p.epoch, p.val_f1 + q.band - Math.max(0, p.val_f1 - q.band)] as [number, number]);
  const mark = { silent: true, animation: false, symbol: "none", label: { show: false } };
  return {
    ...base(t, { left: 48, right: 24, top: 16, bottom: 40 }),
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      formatter: (ps: { seriesId: string; value: [number, number] }[]) => {
        const v = ps.find((p) => p.seriesId === "val");
        const tr = ps.find((p) => p.seriesId === "train");
        return [msg("cmp.chart.epochN", { n: v?.value[0] ?? "" }), v && `${msg("pred.c.valTip")} <b>${v.value[1].toFixed(3)}</b> (${msg("pred.c.plusMinus", { band: q.band.toFixed(3) })})`, tr && `${msg("pred.c.trainTip")} ${tr.value[1].toFixed(3)}`].filter(Boolean).join("<br/>");
      },
    },
    xAxis: { type: "value", name: msg("cmp.chart.epoch"), nameLocation: "middle", nameGap: 26, ...axisName(t), min: 1, max: "dataMax", minInterval: 1, axisLabel: axisLabel(t), ...quiet, splitLine: { show: false } },
    yAxis: { type: "value", min: 0, max: 1, axisLabel: axisLabel(t), ...quiet, ...gridLines(t) },
    series: [
      { id: "band-lo", type: "line", stack: "band", data: lower, symbol: "none", lineStyle: { width: 0 }, silent: true, z: 1 },
      { id: "band-hi", type: "line", stack: "band", data: width, symbol: "none", lineStyle: { width: 0 }, areaStyle: { color: t.accent, opacity: 0.14 }, silent: true, z: 1 },
      {
        id: "train",
        type: "line",
        data: q.curve.map((p) => [p.epoch, p.train_f1] as [number, number]),
        symbol: "none",
        color: t.train,
        lineStyle: { width: 2, type: [2, 4] as number[], color: t.train, cap: "round" },
        z: 2,
      },
      {
        id: "val",
        type: "line",
        data: val,
        symbol: "none",
        color: t.accent,
        lineStyle: { width: 2.5, color: t.accent, join: "round", cap: "round" },
        markLine: { ...mark, lineStyle: { color: t.accent, opacity: 0.3, width: 1, type: [3, 4] as number[] }, data: [{ xAxis: q.best_epoch }] },
        z: 3,
      },
    ],
  };
}

export function priorRows(q: QualityView): TableData {
  return {
    header: [msg("cmp.chart.epoch"), msg("pred.c.valF1"), msg("pred.c.trainF1")],
    rows: q.curve.map((p) => [String(p.epoch), p.val_f1.toFixed(3), p.train_f1.toFixed(3)]),
  };
}

// -- Scaling -----------------------------------------------------------------------------------------

export function speedupOption(s: PredictorScalingView, t: ChartTheme): EChartsCoreOption {
  const labels = s.points.map((p) => String(p.n_gpus));
  return {
    ...base(t, { left: 48, right: 24, top: 16, bottom: 44 }),
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      formatter: (ps: { seriesName: string; marker: string; value: [string, number] }[]) =>
        [msg("pred.c.gpusTip", { n: ps[0]?.value[0] ?? "" }), ...ps.map((p) => `${p.marker} ${esc(p.seriesName)}: <b>${p.value[1].toFixed(2)}x</b>`)].join("<br/>"),
    },
    xAxis: { type: "category", data: labels, name: msg("pred.c.gpusAxis"), nameLocation: "middle", nameGap: 28, ...axisName(t), axisLabel: axisLabel(t), ...axisLine(t) },
    yAxis: { type: "value", min: 0, axisLabel: axisLabel(t), ...quiet, ...gridLines(t) },
    series: [
      {
        type: "line",
        name: msg("pred.c.perfect"),
        data: s.points.map((p) => [String(p.n_gpus), p.n_gpus]),
        symbol: "none",
        color: t.ink2,
        lineStyle: { width: 1.5, type: [5, 5] as number[], color: t.ink2 },
      },
      {
        type: "line",
        name: msg("pred.c.predicted"),
        data: s.points.map((p) => [String(p.n_gpus), p.speedup]),
        symbol: "circle",
        symbolSize: 8,
        color: t.accent,
        itemStyle: { color: t.accent, borderColor: t.surface, borderWidth: 1.5 },
        lineStyle: { width: 2.5, color: t.accent, join: "round", cap: "round" },
      },
    ],
  };
}

export function scalingRows(s: PredictorScalingView): TableData {
  return {
    header: [msg("pred.c.gpusAxis"), msg("pred.c.epochTime"), msg("pred.bm.speedup"), msg("pred.c.efficiency"), msg("pred.c.limit"), msg("pred.c.memGpu"), msg("pred.c.energyRun")],
    rows: s.points.map((p) => [
      String(p.n_gpus),
      fmtSpan(p.epoch_s),
      `${p.speedup.toFixed(2)}x`,
      `${Math.round(p.efficiency * 100)} %`,
      limitName(p.bottleneck),
      p.vram_gb.toFixed(1) + (p.fits ? "" : ` ${msg("pred.c.noFit")}`),
      p.energy_total_wh.toFixed(0),
    ]),
  };
}

// -- Short training of a benchmark --------------------------------------------------------------------

type Study = NonNullable<BenchmarkView["study"]>;

export const fmtLr = (lr: number) => lr.toExponential(1);

function lossOption(points: Study["steps"], t: ChartTheme, x: Record<string, unknown>, name: string, head: (x: number) => string, mark?: number | null): EChartsCoreOption {
  return {
    ...base(t, { left: 8, right: 24, top: 24, bottom: 44, containLabel: true }),
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      formatter: (ps: { value: [number, number] }[]) => (ps[0] ? `${head(ps[0].value[0])}<br/>loss <b>${ps[0].value[1].toFixed(3)}</b>` : ""),
    },
    xAxis: { name, nameLocation: "middle", nameGap: 28, ...axisName(t), ...quiet, splitLine: { show: false }, ...x },
    yAxis: { type: "value", min: 0, axisLabel: axisLabel(t), ...quiet, ...gridLines(t) },
    series: [
      {
        type: "line",
        data: points.map((p) => (p.x === mark ? { value: [p.x, p.loss], symbolSize: 13, itemStyle: { color: t.surface, borderColor: t.accent, borderWidth: 3 } } : [p.x, p.loss])),
        symbol: "circle",
        symbolSize: 5,
        color: t.accent,
        lineStyle: { width: 2, color: t.accent, join: "round", cap: "round" },
      },
    ],
  };
}

/** The loss as the learning rate grows, with the point where it fell fastest marked. */
export const lrSweepOption = (s: Study, t: ChartTheme) =>
  lossOption(s.lr_curve, t, { type: "log", max: "dataMax", axisLabel: { ...axisLabel(t), formatter: (v: number) => v.toExponential(0) } }, "Learning rate", (x) => `LR ${fmtLr(x)}`, s.suggested_lr);

export const stepsOption = (s: Study, t: ChartTheme) =>
  lossOption(s.steps, t, { type: "value", min: 1, max: "dataMax", minInterval: 1, axisLabel: axisLabel(t) }, msg("pred.bm.study.step"), (x) => msg("pred.bm.study.stepN", { n: x }));

export const studyRows = (points: Study["steps"], x: string, fmt: (x: number) => string): TableData => ({
  header: [x, "Loss"],
  rows: points.map((p) => [fmt(p.x), p.loss.toFixed(3)]),
});

// -- Benchmark -----------------------------------------------------------------------------------------

function traces(b: BenchmarkView): string[] {
  return [...new Set(b.rows.map((r) => r.trace))];
}

function batches(b: BenchmarkView): number[] {
  return [...new Set(b.rows.filter((r) => !r.oom).map((r) => r.batch))].sort((x, y) => x - y);
}

/** Bars by batch size, one series per trace mode. */
function perBatch(b: BenchmarkView, t: ChartTheme, pick: (r: BenchmarkView["rows"][number]) => number | null, unit: string, name: string, free?: number | null): EChartsCoreOption {
  const xs = batches(b);
  return {
    ...base(t, { left: 8, right: 24, top: 24, bottom: 44, containLabel: true }),
    tooltip: {
      ...tooltipStyle(t),
      trigger: "axis",
      axisPointer: { type: "shadow" },
      formatter: (ps: { seriesName: string; marker: string; value: number | null; axisValue: string }[]) =>
        [msg("pred.c.batchTip", { n: ps[0]?.axisValue ?? "" }), ...ps.map((p) => `${p.marker} ${msg("pred.bm.trace", { name: esc(p.seriesName) })}: <b>${p.value == null ? "-" : p.value}</b> ${unit}`)].join("<br/>"),
    },
    xAxis: { type: "category", data: xs.map(String), name: msg("pred.c.batchAxis"), nameLocation: "middle", nameGap: 28, ...axisName(t), axisLabel: axisLabel(t), ...axisLine(t) },
    yAxis: { type: "value", name, nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13, align: "left" }, axisLabel: axisLabel(t), ...quiet, ...gridLines(t) },
    series: traces(b).map((trace, i) => ({
      type: "bar",
      name: trace,
      barMaxWidth: 26,
      color: t.series[i % t.series.length],
      itemStyle: { color: t.series[i % t.series.length], borderRadius: [4, 4, 0, 0] },
      data: xs.map((x) => b.rows.find((r) => r.batch === x && r.trace === trace && !r.oom) ?? null).map((r) => (r ? pick(r) : null)),
      markLine:
        free && i === 0
          ? { silent: true, symbol: "none", animation: false, lineStyle: { color: t.ink2, width: 1, type: [4, 4] as number[] }, label: { formatter: msg("pred.c.freeMem", { gb: free }), color: t.ink2, fontFamily: SANS, fontSize: 12, position: "insideEndTop" }, data: [{ yAxis: free }] }
          : undefined,
    })),
  };
}

export const throughputOption = (b: BenchmarkView, t: ChartTheme) => perBatch(b, t, (r) => r.img_s_train ?? null, "img/s", "img/s");
export const vramOption = (b: BenchmarkView, t: ChartTheme) => perBatch(b, t, (r) => r.peak_vram_gb ?? null, "GB", "GB", b.free_vram_gb);

export function traceNames(b: BenchmarkView): { name: string; index: number }[] {
  return traces(b).map((name, index) => ({ name, index }));
}

export function benchmarkRows(b: BenchmarkView): TableData {
  return {
    header: [msg("pred.c.hBatch"), msg("pred.c.hTrace"), msg("pred.c.hTrainImg"), msg("pred.c.hEvalImg"), msg("pred.c.hPeak"), msg("pred.c.hEpochMin"), msg("pred.c.hFits")],
    rows: b.rows.map((r) => [
      String(r.batch),
      r.trace,
      r.img_s_train?.toFixed(1) ?? "-",
      r.img_s_eval?.toFixed(1) ?? "-",
      r.peak_vram_gb?.toFixed(2) ?? "-",
      r.epoch_min?.toFixed(1) ?? "-",
      r.oom ? msg("pred.c.no") : msg("pred.c.yes"),
    ]),
  };
}

// -- Predicted against measured ------------------------------------------------------------------------

const CALIBRATION = "calibration (in-sample)";

/** Predicted and measured epoch time of every run with both, on log axes, with the diagonal of a
 * perfect prediction. Calibration runs (the ones that set a constant) are told apart from the
 * validation ones. */
export function scatterOption(rows: RunPredictionRow[], names: Map<string, string>, t: ChartTheme): EChartsCoreOption {
  const pts = rows.flatMap((r) => (r.predicted_s != null && r.measured_s != null ? [r] : []));
  const values = pts.flatMap((r) => [r.predicted_s!, r.measured_s!]);
  const lo = Math.pow(10, Math.floor(Math.log10(Math.min(...values, 10)) ));
  const hi = Math.pow(10, Math.ceil(Math.log10(Math.max(...values, 100))));
  const dot = (kind: string, color: string) => ({
    type: "scatter",
    name: kind === "Calibration" ? msg("pred.kind.calibration") : msg("pred.kind.validation"),
    data: pts.filter((r) => (r.kind === CALIBRATION) === (kind === "Calibration")).map((r) => ({ value: [r.predicted_s!, r.measured_s!], run: r.run_id, error: r.error_pct })),
    symbolSize: 11,
    itemStyle: { color, borderColor: t.surface, borderWidth: 1.5, opacity: 0.9 },
  });
  const axis = (name: string) => ({ type: "log" as const, min: lo, max: hi, name, nameLocation: "middle" as const, nameGap: 30, ...axisName(t), axisLabel: axisLabel(t, { formatter: (v: number) => fmtSpan(v) }), ...quiet, ...gridLines(t) });
  return {
    ...base(t, { left: 56, right: 24, top: 16, bottom: 48 }),
    tooltip: {
      ...tooltipStyle(t),
      trigger: "item",
      formatter: (p: { data?: { value: [number, number]; run: string; error: number | null } }) =>
        p.data
          ? [esc(names.get(p.data.run) ?? p.data.run), msg("pred.c.predictedTip", { a: fmtSpan(p.data.value[0]), b: fmtSpan(p.data.value[1]) }), `${msg("pred.c.errorTip")} <b>${fmtError(p.data.error)}</b>`].join("<br/>")
          : "",
    },
    xAxis: axis(msg("pred.c.predictedAxis")),
    yAxis: { ...axis(msg("pred.c.measuredAxis")), nameLocation: "end" as const, nameGap: 12, nameTextStyle: { color: t.ink2, fontFamily: SANS, fontSize: 13, align: "left" } },
    series: [
      { type: "line", name: msg("pred.c.perfectPred"), data: [[lo, lo], [hi, hi]], symbol: "none", silent: true, lineStyle: { width: 1.5, type: [5, 5] as number[], color: t.ink2 } },
      dot("Validation", t.accent),
      dot("Calibration", t.series[1] ?? t.valLoss),
    ],
  };
}

export function runsTable(rows: RunPredictionRow[], names: Map<string, string>): TableData {
  return {
    header: [msg("cmp.chart.run"), msg("pred.cost.gpu"), msg("pred.c.hPredEpoch"), msg("pred.r.hError"), msg("pred.r.hBenchmark"), msg("pred.r.hError"), msg("pred.c.hMeasEpoch"), msg("pred.r.hKind")],
    rows: rows.map((r) => [
      names.get(r.run_id) ?? r.run_id,
      r.gpu ?? "-",
      r.predicted_s?.toFixed(1) ?? "-",
      fmtError(r.error_pct),
      r.benchmark_s?.toFixed(1) ?? "-",
      fmtError(r.benchmark_error_pct),
      r.measured_s?.toFixed(1) ?? "-",
      r.kind,
    ]),
  };
}
