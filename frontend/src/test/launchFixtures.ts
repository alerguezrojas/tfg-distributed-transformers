import type { CheckResponse, EstimateView, OverheadView, GpuView, JobDetail, JobRow, LaunchOptions, PrefillResult, QueueItem, QueueView } from "../lib/api";

export function gpu(over: Partial<GpuView> = {}): GpuView {
  return { index: 0, name: "Tesla T4", memory_total_gb: 15, memory_used_gb: 0.1, free_gb: 14.9, utilization_pct: 0, processes: 0, free: true, ...over };
}

const STRATEGIES: LaunchOptions["strategies"] = [
  { name: "single", enabled: true, reason: "", min_gpus: 1, max_gpus: 1, trace_choices: ["simple", "deep"], inspect_supported: true, fixed_batch_precision: false, note: "" },
  { name: "ddp", enabled: false, reason: "Needs 2 GPUs, this machine has 1.", min_gpus: 2, max_gpus: null, trace_choices: ["simple", "deep"], inspect_supported: true, fixed_batch_precision: false, note: "" },
  { name: "heterogeneous", enabled: true, reason: "", min_gpus: 1, max_gpus: 1, trace_choices: ["simple", "deep"], inspect_supported: true, fixed_batch_precision: true, note: "Set per rank in the config for this strategy." },
  { name: "model_parallel", enabled: false, reason: "Needs 2 GPUs, this machine has 1.", min_gpus: 2, max_gpus: null, trace_choices: ["simple"], inspect_supported: false, fixed_batch_precision: false, note: "" },
];

export function launchOptions(over: Partial<LaunchOptions> = {}): LaunchOptions {
  return {
    read_only: false,
    write_locked: false,
    configs: [
      { path: "configs/train.yaml", label: "train.yaml (bigearthnet)", dataset: "bigearthnet", model: "vit_base_patch16_224", epochs: 15, batch_size: 32, seed: 42, img_size: 224, precision: "amp" },
      { path: "configs/panda.yaml", label: "panda.yaml (panda)", dataset: "panda", model: "vit_small_patch16_224", epochs: 30, batch_size: 16, seed: null, img_size: 512, precision: "amp" },
    ],
    strategies: STRATEGIES,
    gpus: [gpu()],
    gpus_note: "",
    default_gpus: { single: [0], ddp: [], heterogeneous: [0], model_parallel: [] },
    models: ["vit_base_patch16_224", "vit_small_patch16_224"],
    estimate_gpus: ["Tesla T4", "RTX 3060 Ti"],
    presets: {
      basic: { monitor: false, trace: "simple", layers: [], fn: [], inspect: [] },
      full: { monitor: true, trace: "simple", layers: ["confusion", "batch-monitor"], fn: ["energy", "timing"], inspect: ["model-summary"] },
    },
    precisions: ["fp32", "tf32", "amp", "bf16"],
    traces: ["simple", "deep"],
    layers: ["plot", "confusion", "batch-monitor", "hooks"],
    fns: ["timing", "energy"],
    inspects: ["model-summary", "grad-monitor", "batch-table", "anomalies"],
    override_keys: ["data.num_workers", "training.lr"],
    machine: null,
    limits: { epochs: [1, 1000], batch_size: [1, 4096], seed: [0, 2147483648], micro_batches: [1, 256] },
    ...over,
  };
}

export function estimateView(over: Partial<EstimateView> = {}): EstimateView {
  return {
    skipped: "", gpu: "Tesla T4", n_gpus: 1, epoch_s: 754, total_s: 11310, total_range_s: [9840, 15834], vram_gb: 9.4, free_gb: 14.9, capacity_gb: 15, fits: true,
    max_batch: 32, energy_wh: 190, time_error: "about 15 %", memory_error: "about 4 %", calibrated: true, basis: "three terms", notes: ["A note of the predictor."],
    advice: "", n_train: 15807, size_source: "the config's metadata", ...over,
  };
}

export function checkResponse(over: Partial<CheckResponse> = {}): CheckResponse {
  return {
    problems: [],
    checks: [
      { id: "form", level: "ok", label: "Form", detail: "Valid." },
      { id: "dataset", level: "ok", label: "Dataset", detail: "The dataset folder exists." },
    ],
    estimate: estimateView(),
    command: ["python", "-m", "src.cli", "train"],
    env: { CUDA_VISIBLE_DEVICES: "0" },
    command_text: "CUDA_VISIBLE_DEVICES=0 python -m src.cli train --strategy single",
    logging: { monitor: false, trace: "simple", layers: [], fn: [], inspect: [] },
    can_launch: true,
    needs_confirmation: false,
    can_queue: true,
    queue_needs_confirmation: false,
    ...over,
  };
}

export function jobRow(over: Partial<JobRow> = {}): JobRow {
  return {
    id: "06122026_100000_ab12", status: "running", started: 1_796_551_200, gpus: [0], strategy: "single", config: "configs/train.yaml",
    model: "vit_base_patch16_224", command_short: "src.cli train --strategy single", exit_code: null, run_id: null, ...over,
  };
}

export function jobDetail(over: Partial<JobDetail> = {}): JobDetail {
  return {
    ...jobRow(), command: ["python", "-m", "src.cli", "train"], command_text: "python -m src.cli train --strategy single",
    tail: "Epoch 1/15\nloss 0.52", tail_truncated: false, user: "u", git: "abc1234", ...over,
  };
}

export function overheadView(over: Partial<OverheadView> = {}): OverheadView {
  return {
    monitor_on: true, deep_on: false, model_runs: false, monitor: null, deep: null,
    reference_monitor_pct: 9, reference_deep_factor: 3, reference_source: "docs/research/datos/sobrecoste_inspeccion.csv", ...over,
  };
}

export function queueItem(over: Partial<QueueItem> = {}): QueueItem {
  return { id: "a1b2c3d4", position: 1, queued: 1_796_551_200, user: "ale", gpus: [0], strategy: "single", config: "configs/train.yaml", model: "vit_tiny_patch16_224", command_short: "src.cli train --strategy single --model vit_tiny_patch16_224", ...over };
}

export function queueView(over: Partial<QueueView> = {}): QueueView {
  return { worker: "stopped", pending: [], done: [], ...over };
}

export function prefillResult(over: Partial<PrefillResult> = {}): PrefillResult {
  return {
    source: { kind: "run", id: "01122026_100000", label: "1 Dec 10:00 vit_small, AMP" },
    form: { strategy: "single", config: "configs/train.yaml", model: "vit_small_patch16_224", epochs: 10, seed: 7, batch_size: 16, precision: "bf16", gpus: [0], logging: { preset: "basic", monitor: false, trace: "simple", layers: [], fn: [], inspect: [] }, overrides: { "training.lr": "0.002" } },
    notes: [],
    ...over,
  };
}
