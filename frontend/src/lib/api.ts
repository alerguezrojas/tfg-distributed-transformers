import { getLang } from "../i18n";
import type { components } from "../api/schema";

export type RunRow = components["schemas"]["RunRow"];
export type DiskView = components["schemas"]["DiskView"];
export type DiskRun = components["schemas"]["DiskRun"];
export type DiskFile = components["schemas"]["DiskFile"];
export type ImportResult = components["schemas"]["ImportResult"];
export type RunStanding = components["schemas"]["RunStanding"];
export type BestRun = components["schemas"]["BestRun"];
export type RunDetail = components["schemas"]["RunDetail"];
export type LiveProgress = components["schemas"]["LiveProgress"];
export type TrainingView = components["schemas"]["TrainingView"];
export type ReplayData = components["schemas"]["ReplayView"];
export type ReplaySamples = components["schemas"]["ReplaySamples"];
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
export type CamEvolution = components["schemas"]["CamEvolution"];
export type CamEpoch = components["schemas"]["CamEpoch"];
export type EmbeddingView = components["schemas"]["EmbeddingView"];
export type EmbeddingPoint = components["schemas"]["EmbeddingPoint"];
export type DynamicsView = components["schemas"]["DynamicsView"];
export type DynamicsSample = components["schemas"]["DynamicsSample"];
export type FlipCount = components["schemas"]["FlipCount"];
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
export type RecommendView = components["schemas"]["RecommendView"];
export type PredictorScalingView = components["schemas"]["PredictorScalingView"];
export type BenchmarkItem = components["schemas"]["BenchmarkItem"];
export type BenchmarkView = components["schemas"]["BenchmarkView"];
export type RunPredictions = components["schemas"]["RunPredictions"];
export type RunPredictionRow = components["schemas"]["RunPredictionRow"];
export type PredictionSetup = components["schemas"]["PredictionSetup"];
export type RunChanges = components["schemas"]["RunChanges"];
export type RunNoteView = components["schemas"]["RunNoteView"];
export type NoteBody = components["schemas"]["NoteBody"];
export type NotesStatus = components["schemas"]["NotesStatus"];
export type SavedComparison = components["schemas"]["SavedComparisonView"];
export type SavedComparisonList = components["schemas"]["SavedComparisons"];
export type ComparisonBody = components["schemas"]["ComparisonBody"];
export type ComparisonRename = components["schemas"]["ComparisonRename"];
export type RunCheckView = components["schemas"]["RunCheckView"];
export type RunCheckRow = components["schemas"]["RunCheckRow"];
export type RunLiveEstimate = components["schemas"]["RunLiveEstimate"];
export type LiveBoard = components["schemas"]["LiveBoard"];
export type RemoteSync = components["schemas"]["RemoteSync"];
export type LiveRun = components["schemas"]["LiveRun"];
export type LiveGpu = components["schemas"]["LiveGpu"];
export type LaunchOptions = components["schemas"]["LaunchOptions"];
export type LaunchForm = components["schemas"]["LaunchForm"];
export type LaunchRequest = components["schemas"]["LaunchRequest"];
export type LaunchResult = components["schemas"]["LaunchResult"];
export type CheckResponse = components["schemas"]["CheckResponse"];
export type CheckItem = components["schemas"]["CheckItem"];
export type EstimateView = components["schemas"]["EstimateView"];
export type OverheadView = components["schemas"]["OverheadView"];
export type GpuView = components["schemas"]["GpuView"];
export type StrategyChoice = components["schemas"]["StrategyChoice"];
export type ConfigChoice = components["schemas"]["ConfigChoice"];
export type LoggingPreset = components["schemas"]["LoggingPreset"];
export type QueueView = components["schemas"]["QueueView"];
export type QueueItem = components["schemas"]["QueueItem"];
export type QueueDone = components["schemas"]["QueueDone"];
export type QueueAdded = components["schemas"]["QueueAdded"];
export type SweepForm = components["schemas"]["SweepForm"];
export type SweepRequest = components["schemas"]["SweepRequest"];
export type SweepCheck = components["schemas"]["SweepCheck"];
export type SweepAdded = components["schemas"]["SweepAdded"];
export type SweepView = components["schemas"]["SweepView"];
export type SweepItem = components["schemas"]["SweepItem"];
export type PrefillResult = components["schemas"]["PrefillResult"];
export type JobRow = components["schemas"]["JobRow"];
export type JobDetail = components["schemas"]["JobDetail"];
export type FormulaRow = components["schemas"]["FormulaRow"];
export type ModelCatalog = components["schemas"]["ModelCatalogView"];
export type ModelRow = components["schemas"]["ModelRow"];
export type ModelStage = components["schemas"]["ModelStage"];
export type ModelView = components["schemas"]["ModelView"];
export type DatasetRow = components["schemas"]["DatasetRow"];
export type DatasetView = components["schemas"]["DatasetView"];
export type WorthMachine = components["schemas"]["WorthMachine"];
export type WorthRun = components["schemas"]["WorthRun"];
export type DatasetCopies = components["schemas"]["DatasetCopies"];
export type DatasetSizes = components["schemas"]["DatasetSizes"];
export type DatasetDistribution = components["schemas"]["DatasetDistribution"];
export type SplitDistribution = components["schemas"]["SplitDistribution"];
export type DatasetExample = components["schemas"]["DatasetExample"];
export type XrayIndex = components["schemas"]["XrayIndex"];
export type DiagnosisAnswer = components["schemas"]["DiagnosisAnswer"];
export type Diagnosis = components["schemas"]["Diagnosis"];
export type CloudView = components["schemas"]["CloudView"];
export type DepthView = components["schemas"]["DepthView"];
export type SheetsView = components["schemas"]["SheetsView"];
export type DuelView = components["schemas"]["DuelView"];
export type ReliefView = components["schemas"]["ReliefView"];
export type DepthEpoch = components["schemas"]["DepthEpoch"];
export type FlowIndex = components["schemas"]["FlowIndex"];
export type FlowShape = components["schemas"]["FlowShape"];
export type FlowFrame = components["schemas"]["FlowFrame"];
export type FlowArray = components["schemas"]["FlowArray"];
export type FlowNeuron = components["schemas"]["FlowNeuron"];
export type FlowTensors = components["schemas"]["FlowTensors"];
export type XraySampleInfo = components["schemas"]["XraySampleInfo"];
export type XraySample = components["schemas"]["XraySample"];
export type XrayAttention = components["schemas"]["XrayAttention"];
export type XrayStep = components["schemas"]["XrayStep"];
export type XrayModule = components["schemas"]["XrayModule"];
export type XrayBlockTime = components["schemas"]["XrayBlockTime"];

export type ClassifyInfo = components["schemas"]["ClassifyInfo"];
export type Classification = components["schemas"]["Classification"];
export type ClassMap = components["schemas"]["ClassMap"];
export type Explanation = components["schemas"]["Explanation"];
export type RunReport = components["schemas"]["RunReport"];
export type RunInspection = components["schemas"]["RunInspection"];
export type MapState = components["schemas"]["MapState"];
export type DatasetMap = components["schemas"]["DatasetMap"];
export type DownloadState = components["schemas"]["DownloadState"];
export type BenchmarkJob = components["schemas"]["BenchmarkJob"];
export type BenchmarkRequest = components["schemas"]["BenchmarkRequest"];
export type DownloadKind = components["schemas"]["DownloadRequest"]["kind"];
export type OutlineRun = components["schemas"]["OutlineRun"];
export type ExploreFamily = components["schemas"]["ExploreFamily"];
export type ExploreFamilies = components["schemas"]["ExploreFamilies"];
export type ExploreModel = components["schemas"]["ExploreModel"];
export type ExploreModels = components["schemas"]["ExploreModels"];
export type ModelPoint = components["schemas"]["ModelPointXY"];
export type ModelSearch = components["schemas"]["ModelSearch"];
export type ExploreDataset = components["schemas"]["ExploreDataset"];
export type ExploreDatasets = components["schemas"]["ExploreDatasets"];
export type HubDataset = components["schemas"]["HubDataset"];
export type HubSearch = components["schemas"]["HubSearch"];
export type HubDetail = components["schemas"]["HubDetail"];
export type HubLabel = components["schemas"]["HubLabel"];
export type HubTraining = components["schemas"]["HubTraining"];
export type DatasetOrigin = components["schemas"]["DatasetOrigin"];
export type HubSamples = components["schemas"]["HubSamples"];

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

/** The ApiError of a failed response: FastAPI's ``detail`` is a sentence (ours) or a list of
 * validation errors (Pydantic). */
async function failure(res: Response): Promise<ApiError> {
  let detail = res.statusText;
  try {
    const body = (await res.json()) as { detail?: unknown };
    if (typeof body.detail === "string") detail = body.detail;
    else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg?: string }) => d.msg ?? "").filter(Boolean).join("; ") || detail;
  } catch {
    // not JSON: keep the status text
  }
  return new ApiError(res.status, detail);
}

export async function getJson<T>(path: string): Promise<T> {
  // The server words its phrases (verdicts, notes) in the language of the page.
  const res = await fetch(path, { headers: { Accept: "application/json", "X-Paravit-Lang": getLang() } });
  if (!res.ok) throw await failure(res);
  return (await res.json()) as T;
}

/** The writes of the Launch page and of the Explore views. ``action`` is the value of the header the server requires
 * (``X-Paravit-Action``): a custom header forces a CORS preflight that no other site can pass. */
export type WriteAction = "check" | "launch" | "stop" | "queue" | "download" | "benchmark" | "note" | "report" | "inspect" | "map" | "disk-delete" | "classify" | "comparison" | "import";

export async function postJson<T>(path: string, action: WriteAction, body: unknown, method: "POST" | "DELETE" = "POST"): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: { Accept: "application/json", "Content-Type": "application/json", "X-Paravit-Action": action, "X-Paravit-Lang": getLang() },
    body: method === "DELETE" ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw await failure(res);
  return (await res.json()) as T;
}

/** A write whose body is a file: the image itself, with its type, behind the same guard. */
export async function postFile<T>(path: string, action: WriteAction, file: Blob, type: string): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { Accept: "application/json", "Content-Type": type, "X-Paravit-Action": action, "X-Paravit-Lang": getLang() },
    body: file,
  });
  if (!res.ok) throw await failure(res);
  return (await res.json()) as T;
}

export function query(params: Record<string, string | number | boolean | null | undefined>): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v != null) q.set(k, String(v));
  const text = q.toString();
  return text ? `?${text}` : "";
}

export const runPath = (id: string, tail: string) => `/api/runs/${encodeURIComponent(id)}/${tail}`;
const mapPath = (name: string) => `/api/datasets/${encodeURIComponent(name)}/map`;

export const api = {
  runs: () => getJson<RunRow[]>("/api/runs"),
  importRuns: (zip: Blob) => postFile<ImportResult>("/api/runs/import", "import", zip, "application/zip"),
  standing: (id: string) => getJson<RunStanding | null>(runPath(id, "standing")),
  bestRuns: () => getJson<BestRun[]>("/api/runs/best"),
  run: (id: string) => getJson<RunDetail>(`/api/runs/${encodeURIComponent(id)}`),
  training: (id: string) => getJson<TrainingView>(runPath(id, "training")),
  replay: (id: string) => getJson<ReplayData>(runPath(id, "replay")),
  log: (id: string, lines?: number) => getJson<RunLog>(runPath(id, "log") + query({ lines })),
  classifyInfo: (id: string) => getJson<ClassifyInfo>(runPath(id, "classify")),
  classify: (id: string, file: Blob, type: string, ask: { explain?: boolean; place?: boolean } = {}) =>
    postFile<Classification>(runPath(id, "classify") + query({ explain: ask.explain || null, place: ask.place || null }), "classify", file, type),
  report: (id: string) => getJson<RunReport>(runPath(id, "report")),
  inspection: (id: string) => getJson<RunInspection>(runPath(id, "inspection")),
  inspect: (id: string) => postJson<RunInspection>(runPath(id, "inspection"), "inspect", {}),
  datasetMap: (name: string) => getJson<MapState>(mapPath(name)),
  makeDatasetMap: (name: string, network: string) => postJson<MapState>(mapPath(name), "map", { network }),
  datasetMapPoints: (name: string) => getJson<DatasetMap>(`${mapPath(name)}/points`),
  /** ``made``: another map has other images under the same address. */
  datasetMapImage: (name: string, i: number, made: number) => `${mapPath(name)}/images/${i}?v=${made}`,
  writeReport: (id: string) => postJson<RunReport>(runPath(id, "report"), "report", {}),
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
  camEvolution: (id: string, k: number) => getJson<CamEvolution>(runPath(id, `cases/${k}/evolution`)),
  embeddings: (id: string, epoch: number | null, method: "pca" | "umap") =>
    getJson<EmbeddingView>(runPath(id, "embeddings") + query({ epoch, method })),
  diagnosis: (id: string) => getJson<Diagnosis>(runPath(id, "diagnosis")),
  cloud: (id: string) => getJson<CloudView>(runPath(id, "cloud")),
  depth: (id: string) => getJson<DepthView>(runPath(id, "depth")),
  sheets: (id: string) => getJson<SheetsView>(runPath(id, "sheets")),
  duel: (runs: string[], first: string | null, second: string | null) =>
    getJson<DuelView>(`/api/compare/duel?${new URLSearchParams({ runs: runs.join(","), ...(first && { first }), ...(second && { second }) })}`),
  relief: (id: string) => getJson<ReliefView>(runPath(id, "relief")),
  flow: (id: string) => getJson<FlowIndex>(runPath(id, "flow")),
  flowFrame: (id: string, step: number, sample: number) => getJson<FlowFrame>(runPath(id, "flow/frame") + query({ step, sample })),
  flowNeuron: (id: string, sample: number, block: number, neuron: number) =>
    getJson<FlowNeuron>(runPath(id, "flow/neuron") + query({ sample, block, neuron })),
  flowTensors: (id: string, step: number, block: number) => getJson<FlowTensors>(runPath(id, "flow/tensors") + query({ step, block })),
  /** Only the tokens that come into the block (``x``) and the ones that go out (``out``). */
  flowTokens: (id: string, step: number, block: number) => getJson<FlowTensors>(runPath(id, "flow/tensors") + query({ step, block, tokens: "true" })),
  xray: (id: string) => getJson<XrayIndex>(runPath(id, "xray")),
  xraySample: (id: string, epoch: number, sample: number) =>
    getJson<XraySample>(runPath(id, "xray/sample") + query({ epoch, sample })),
  xrayAttention: (id: string, epoch: number, sample: number, block: number, head: number) =>
    getJson<XrayAttention>(runPath(id, "xray/attention") + query({ epoch, sample, block, head })),
  xrayStep: (id: string, epoch: number) => getJson<XrayStep>(runPath(id, "xray/step") + query({ epoch })),
  dynamics: (id: string) => getJson<DynamicsView>(runPath(id, "dynamics")),
  compare: (ids: string[], aggregate: boolean | null) =>
    getJson<CompareView>("/api/compare" + query({ runs: ids.join(","), aggregate })),
  comparisons: () => getJson<SavedComparisonList>("/api/comparisons"),
  saveComparison: (body: ComparisonBody) => postJson<SavedComparison>("/api/comparisons", "comparison", body),
  renameComparison: (id: string, body: ComparisonRename) => postJson<SavedComparison>(`/api/comparisons/${encodeURIComponent(id)}`, "comparison", body),
  deleteComparison: (id: string, seen: string) =>
    postJson<SavedComparisonList>(`/api/comparisons/${encodeURIComponent(id)}` + query({ seen }), "comparison", null, "DELETE"),
  predictorOptions: () => getJson<PredictorOptions>("/api/predictor/options"),
  estimate: (p: PredictorParams) => getJson<PredictionView>("/api/predictor/estimate" + query({ ...p })),
  predictorQuality: (p: PredictorParams) => getJson<QualityView>("/api/predictor/quality" + query({ ...p })),
  recommend: (p: PredictorParams, hours: number | null) => getJson<RecommendView>("/api/predictor/recommend" + query({ ...p, hours })),
  predictorScaling: (p: PredictorParams) => getJson<PredictorScalingView>("/api/predictor/scaling" + query({ ...p })),
  benchmarks: () => getJson<BenchmarkItem[]>("/api/predictor/benchmarks"),
  benchmark: (id: string, epochs: number) =>
    getJson<BenchmarkView>(`/api/predictor/benchmarks/${encodeURIComponent(id)}` + query({ epochs })),
  runPredictions: () => getJson<RunPredictions>("/api/predictor/runs"),
  predictionSetup: (id: string) => getJson<PredictionSetup>(runPath(id, "prediction")),
  changes: (id: string) => getJson<RunChanges>(runPath(id, "changes")),
  notesStatus: () => getJson<NotesStatus>("/api/notes"),
  writeNote: (id: string, note: NoteBody) => postJson<RunNoteView>(runPath(id, "note"), "note", note),
  runCheck: (id: string) => getJson<RunCheckView>(runPath(id, "check")),
  runEstimate: (id: string) => getJson<RunLiveEstimate>(runPath(id, "estimate")),
  disk: () => getJson<DiskView>("/api/disk"),
  diskCompact: () => getJson<components["schemas"]["DiskCompact"]>("/api/disk/compact"),
  deleteCheckpoints: (run_id: string, files: DiskFile[]) =>
    postJson<components["schemas"]["Deleted"]>("/api/disk/checkpoints/delete", "disk-delete", { run_id, files }),
  launchOptions: () => getJson<LaunchOptions>("/api/launch/options"),
  launchCheck: (form: LaunchForm) => postJson<CheckResponse>("/api/launch/check", "check", form),
  launch: (req: LaunchRequest) => postJson<LaunchResult>("/api/launch", "launch", req),
  prefill: (from: { kind: "run" | "job"; id: string }) => getJson<PrefillResult>("/api/launch/prefill" + query({ [from.kind]: from.id })),
  queue: () => getJson<QueueView>("/api/queue"),
  queueAdd: (req: LaunchRequest) => postJson<QueueAdded>("/api/queue", "queue", req),
  sweeps: () => getJson<SweepView[]>("/api/sweeps"),
  sweepCheck: (req: SweepForm) => postJson<SweepCheck>("/api/sweeps/check", "check", req),
  sweepAdd: (req: SweepRequest) => postJson<SweepAdded>("/api/sweeps", "queue", req),
  sweepCancel: (id: string) => postJson<SweepView[]>(`/api/sweeps/${encodeURIComponent(id)}`, "queue", null, "DELETE"),
  queueRemove: (id: string) => postJson<QueueView>(`/api/queue/${encodeURIComponent(id)}`, "queue", null, "DELETE"),
  queueMove: (id: string, direction: "up" | "down") => postJson<QueueView>(`/api/queue/${encodeURIComponent(id)}/move`, "queue", { direction }),
  queuePause: () => postJson<QueueView>("/api/queue/pause", "queue", {}),
  queueResume: () => postJson<QueueView>("/api/queue/resume", "queue", {}),
  jobs: () => getJson<JobRow[]>("/api/jobs"),
  live: () => getJson<LiveBoard>("/api/live"),
  job: (id: string) => getJson<JobDetail>(`/api/jobs/${encodeURIComponent(id)}`),
  stopJob: (id: string) => postJson<JobDetail>(`/api/jobs/${encodeURIComponent(id)}/stop`, "stop", {}),
  datasets: () => getJson<DatasetRow[]>("/api/datasets"),
  dataset: (name: string) => getJson<DatasetView>(`/api/datasets/${encodeURIComponent(name)}`),
  exploreDatasets: () => getJson<ExploreDatasets>("/api/explore/datasets"),
  exploreModels: () => getJson<ExploreModels>("/api/explore/models"),
  exploreFamilies: () => getJson<ExploreFamilies>("/api/explore/models/families"),
  searchModels: (q: string, limit: number, offset: number, family = "") => getJson<ModelSearch>("/api/explore/models/search" + query({ q, limit, offset, family: family || null })),
  hubSearch: (q: string) => getJson<HubSearch>("/api/explore/hub/search" + query({ q })),
  hubDataset: (dataset: string) => getJson<HubDetail>("/api/explore/hub/dataset" + query({ dataset })),
  hubTraining: (dataset: string, column: string) => getJson<HubTraining>("/api/explore/hub/training" + query({ dataset, column })),
  hubSamples: (dataset: string) => getJson<HubSamples>("/api/explore/hub/samples" + query({ dataset })),
  download: (what: { kind: DownloadKind; name: string }) => postJson<DownloadState>("/api/downloads", "download", what),
  stopDownload: (id: string) => postJson<DownloadState>(`/api/downloads/${encodeURIComponent(id)}/stop`, "stop", {}),
  benchmarkJobs: () => getJson<BenchmarkJob[]>("/api/benchmarks"),
  startBenchmark: (what: BenchmarkRequest) => postJson<BenchmarkJob>("/api/benchmarks", "benchmark", what),
  stopBenchmark: (id: string) => postJson<BenchmarkJob>(`/api/benchmarks/${encodeURIComponent(id)}/stop`, "stop", {}),
  models: () => getJson<ModelCatalog>("/api/models"),
  model: (name: string) => getJson<ModelView>(`/api/models/${encodeURIComponent(name)}`),
  speedup: (ids: string[], baseline: string | null) =>
    getJson<SpeedupView>("/api/compare/speedup" + query({ runs: ids.join(","), baseline })),
};

/** The JPEG of case ``k`` (``Case.index``) at ``epoch``: the tissue itself or its Grad-CAM map. */
export function caseImageUrl(id: string, k: number, layer: "tissue" | "cam", epoch: number | null): string {
  return runPath(id, `cases/${k}/image`) + query({ layer, epoch });
}
