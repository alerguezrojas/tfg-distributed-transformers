import { getLang } from "../i18n";
import type { components } from "../api/schema";

export type RunRow = components["schemas"]["RunRow"];
export type BestRun = components["schemas"]["BestRun"];
export type RunDetail = components["schemas"]["RunDetail"];
export type LiveProgress = components["schemas"]["LiveProgress"];
export type TrainingView = components["schemas"]["TrainingView"];
export type TrainingCurves = components["schemas"]["TrainingCurves"];
export type TrainingPace = components["schemas"]["TrainingPace"];
export type TrainingSystem = components["schemas"]["TrainingSystem"];
export type SystemGpu = components["schemas"]["SystemGpu"];
export type RunLog = components["schemas"]["RunLog"];
export type RunLayers = components["schemas"]["RunLayers"];
export type LayerHeatmap = components["schemas"]["LayerHeatmap"];
export type EpochMap = components["schemas"]["EpochMap"];
export type LayerStudy = components["schemas"]["LayerStudy"];
export type LlrdStudy = components["schemas"]["LlrdStudy"];
export type ArchitectureView = components["schemas"]["ArchitectureView"];
export type AttentionEntropy = components["schemas"]["AttentionEntropy"];
export type RunHistograms = components["schemas"]["RunHistograms"];
export type HistogramSet = components["schemas"]["HistogramSet"];
export type RunAlerts = components["schemas"]["RunAlerts"];
export type AlertRow = components["schemas"]["AlertRow"];
export type MetricSeries = components["schemas"]["MetricSeries"];
export type ClassReport = components["schemas"]["ClassReport"];
export type CaseSet = components["schemas"]["CaseSet"];
export type Case = components["schemas"]["Case"];
export type SamplePoint = components["schemas"]["SamplePoint"];
export type CompareView = components["schemas"]["CompareView"];
export type CompareRun = components["schemas"]["CompareRun"];
export type CompareSeries = components["schemas"]["CompareSeries"];
export type CompareTable = components["schemas"]["CompareTable"];
export type CompareCurveSet = components["schemas"]["CompareCurveSet"];
export type SpeedupView = components["schemas"]["SpeedupView"];
export type PredictorOptions = components["schemas"]["PredictorOptions"];
export type PredictorParams = components["schemas"]["PredictorParams"];
export type PredictionView = components["schemas"]["PredictionView"];
export type QualityView = components["schemas"]["QualityView"];
export type PredictorScalingView = components["schemas"]["PredictorScalingView"];
export type BenchmarkItem = components["schemas"]["BenchmarkItem"];
export type BenchmarkView = components["schemas"]["BenchmarkView"];
export type RunPredictions = components["schemas"]["RunPredictions"];
export type RunPredictionRow = components["schemas"]["RunPredictionRow"];
export type PredictionSetup = components["schemas"]["PredictionSetup"];
export type FormulaRow = components["schemas"]["FormulaRow"];

export interface ArchitectureParams {
  metric?: string;
  sample?: number | null;
  block?: number | null;
  theme?: "light" | "dark";
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export async function getJson<T>(path: string): Promise<T> {
  // The server words its phrases (verdicts, notes) in the language of the page.
  const res = await fetch(path, { headers: { Accept: "application/json", "X-Paravit-Lang": getLang() } });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // not JSON: keep the status text
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export function query(params: Record<string, string | number | boolean | null | undefined>): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v != null) q.set(k, String(v));
  const text = q.toString();
  return text ? `?${text}` : "";
}

export const runPath = (id: string, tail: string) => `/api/runs/${encodeURIComponent(id)}/${tail}`;

export const api = {
  runs: () => getJson<RunRow[]>("/api/runs"),
  bestRuns: () => getJson<BestRun[]>("/api/runs/best"),
  run: (id: string) => getJson<RunDetail>(`/api/runs/${encodeURIComponent(id)}`),
  training: (id: string) => getJson<TrainingView>(runPath(id, "training")),
  log: (id: string, lines?: number) => getJson<RunLog>(runPath(id, "log") + query({ lines })),
  layers: (id: string) => getJson<RunLayers>(runPath(id, "layers")),
  layerStudy: (id: string) => getJson<LayerStudy>(runPath(id, "layer-study")),
  architecture: (id: string, p: ArchitectureParams) =>
    getJson<ArchitectureView>(runPath(id, "architecture") + query({ metric: p.metric, sample: p.sample, block: p.block, theme: p.theme })),
  attention: (id: string, sample: number | null) =>
    getJson<AttentionEntropy>(runPath(id, "attention") + query({ sample })),
  histograms: (id: string, kind?: string, group?: string) =>
    getJson<RunHistograms>(runPath(id, "histograms") + query({ kind, group })),
  alerts: (id: string) => getJson<RunAlerts>(runPath(id, "alerts")),
  classes: (id: string) => getJson<ClassReport>(runPath(id, "classes")),
  cases: (id: string) => getJson<CaseSet>(runPath(id, "cases")),
  compare: (ids: string[], aggregate: boolean | null) =>
    getJson<CompareView>("/api/compare" + query({ runs: ids.join(","), aggregate })),
  predictorOptions: () => getJson<PredictorOptions>("/api/predictor/options"),
  estimate: (p: PredictorParams) => getJson<PredictionView>("/api/predictor/estimate" + query({ ...p })),
  predictorQuality: (p: PredictorParams) => getJson<QualityView>("/api/predictor/quality" + query({ ...p })),
  predictorScaling: (p: PredictorParams) => getJson<PredictorScalingView>("/api/predictor/scaling" + query({ ...p })),
  benchmarks: () => getJson<BenchmarkItem[]>("/api/predictor/benchmarks"),
  benchmark: (id: string, epochs: number) =>
    getJson<BenchmarkView>(`/api/predictor/benchmarks/${encodeURIComponent(id)}` + query({ epochs })),
  runPredictions: () => getJson<RunPredictions>("/api/predictor/runs"),
  predictionSetup: (id: string) => getJson<PredictionSetup>(runPath(id, "prediction")),
  speedup: (ids: string[], baseline: string | null) =>
    getJson<SpeedupView>("/api/compare/speedup" + query({ runs: ids.join(","), baseline })),
};

/** The JPEG of case ``k`` (``Case.index``) at ``epoch``: the tissue itself or its Grad-CAM map. */
export function caseImageUrl(id: string, k: number, layer: "tissue" | "cam", epoch: number | null): string {
  return runPath(id, `cases/${k}/image`) + query({ layer, epoch });
}
