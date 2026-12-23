// Toy answers of the Predictor API, with the shape of schemas.py (the numbers are made up).
import type { BenchmarkView, PredictionView, PredictorOptions, PredictorParams, PredictorScalingView, QualityView, RecommendView, RunPredictionRow, RunPredictions } from "../lib/api";

export const DEFAULTS: PredictorParams = {
  model: "vit_base_patch16_224",
  gpu: "Tesla T4",
  strategy: "ddp",
  n_gpus: 2,
  micro_batches: 4,
  precision: "fp32",
  disk: "ssd",
  dataset: "bigearthnet_subset",
  train: 5000,
  val: null,
  batch: 96,
  epochs: 15,
  img_size: 224,
  in_chans: 3,
  num_classes: 19,
  rc: null,
};

export function options(): PredictorOptions {
  return {
    models: [
      { name: "vit_tiny_patch16_224", params_m: 5.7, gflops_fwd: 1.3 },
      { name: "vit_base_patch16_224", params_m: 85.8, gflops_fwd: 17.6 },
    ],
    seen_models: ["swin_tiny_patch4_window7_224"],
    gpus: [
      { name: "Tesla T4", vram_gb: 16, fp32_tflops: 8.1, power_calibrated: true, throughput_fit: "measured" },
      { name: "H100", vram_gb: 80, fp32_tflops: 60, power_calibrated: false, throughput_fit: "transferred" },
    ],
    strategies: ["single", "ddp", "model_parallel"],
    precisions: ["fp32", "amp"],
    disks: ["ssd", "nvme"],
    img_sizes: [224, 512],
    datasets: [
      { id: "bigearthnet_subset", label: "BigEarthNet, 5,000-image subset", train: 5000, val: null, in_chans: 3, num_classes: 19 },
      { id: "panda", label: "PANDA, project split", train: 7433, val: 1593, in_chans: 3, num_classes: 6 },
    ],
    defaults: DEFAULTS,
    limits: { n_gpus: [1, 8], batch: [1, 4096], epochs: [1, 1000], train: [100, 5000000], micro_batches: [1, 64], rc: [0, 5000] },
  };
}

export function estimate(over: Partial<PredictionView["answer"]> = {}, trust: Partial<PredictionView["trust"]> = {}): PredictionView {
  return {
    params: DEFAULTS,
    profile: { name: "vit_base_patch16_224", params_m: 85.8, gflops_fwd: 17.6, calibrated: true, saved_gb_per_img: 0.1182 },
    answer: {
      sentence: "vit_base on 2 x T4 (ddp): 2 min per epoch.",
      epoch_s: 119.97,
      train_epoch_s: 100.35,
      eval_epoch_s: 19.6,
      total_s: 1799.5,
      train_total_s: 1505.3,
      epochs: 15,
      batch_per_gpu: 48,
      vram_gb: 7.0,
      gpu_vram_gb: 16,
      fits: true,
      recommended_batch: 64,
      energy_epoch_wh: 4.2,
      energy_total_wh: 62.9,
      bottleneck: "compute",
      speedup: 1.91,
      efficiency: 0.96,
      train_ips_per_gpu: 26,
      throughput_source: "FLOPs only",
      ...over,
    },
    time_rows: [
      { term: "Compute", value: "96 s", formula: "N / (r_c x n_gpus)" },
      { term: "Time per epoch", value: "1.7 min", formula: "max(96, 38) + 4.5, compute-bound" },
    ],
    memory_rows: [
      { term: "Activations", value: "5.62 GB", formula: "48 x 0.99 x 0.118 GB/img" },
      { term: "Total", value: "7.0 GB", formula: "16 GB available, fits, max batch 64" },
    ],
    energy_rows: [
      { term: "Power / GPU", value: "64 W", formula: "measured calibration" },
      { term: "Energy total (15 ep)", value: "62.9 Wh", formula: "energy per epoch x epochs" },
    ],
    assumptions: "Assumptions: r_c = 26 img/s per GPU at fp32.",
    energy_note: "DDP scales well here.",
    energy_caption: "Power does not depend on precision.",
    notes: ["Gradient sync uses a nominal bandwidth."],
    calibrated_with_rc: false,
    trust: { gpu: "Tesla T4", n_runs: 50, median_abs_pct: 15.63, sentence: "Against 50 real runs on this GPU the median time error is 16 %.", done: 186, total: 186, running: false, ...trust },
  };
}

export function recommendation(over: Partial<RecommendView> = {}): RecommendView {
  const batch = (batch_per_gpu: number, epoch_s: number, chosen = false) => ({ batch_per_gpu, batch: 2 * batch_per_gpu, epoch_s, vram_gb: batch_per_gpu / 10, energy_epoch_wh: 2, epochs_fit: Math.floor((4 * 3600) / epoch_s), chosen });
  return {
    params: { ...DEFAULTS, strategy: "ddp", n_gpus: 2, precision: "amp", batch: 64, epochs: 240 },
    n_gpus_available: 2,
    batch_per_gpu: 32,
    epoch_s: 60,
    vram_gb: 3.2,
    gpu_vram_gb: 16,
    bottleneck: "compute",
    reason: "saturated",
    single_as_fast: false,
    hours: 4,
    epochs_fit: 240,
    epochs_safe: 207,
    options: [batch(16, 80), batch(32, 60, true), batch(64, 59)],
    notes: [],
    trust: estimate().trust,
    ...over,
  };
}

export function quality(): QualityView {
  return {
    prior_applies: true,
    prior_note: "Anchored to BigEarthNet runs of this model family and scaled to the dataset size.",
    expected_best_f1: 0.549,
    band: 0.02,
    confidence: "high",
    best_epoch: 7,
    early_stop_epoch: 15,
    curve: [1, 2, 3, 4].map((e) => ({ epoch: e, val_f1: 0.2 * e, train_f1: 0.25 * e })),
    notes: [],
    groups: [
      { gpu: "Tesla T4", kind: "validation (out-of-sample)", n: 46, median_abs_pct: 16.7, mean_signed_pct: -3.2, within_pct: 0.565 },
      { gpu: "Tesla T4", kind: "calibration (in-sample)", n: 4, median_abs_pct: 9.4, mean_signed_pct: -4.4, within_pct: 0.75 },
    ],
    done: 186,
    total: 186,
    running: false,
  };
}

export function scaling(): PredictorScalingView {
  const pts = [1, 2, 4, 8].map((n, i) => ({ n_gpus: n, epoch_s: 200 / n, train_epoch_s: 190 / n, speedup: [1, 1.91, 3.51, 4.14][i]!, efficiency: [1, 0.96, 0.88, 0.52][i]!, bottleneck: "compute", vram_gb: 7, fits: true, energy_total_wh: 60 }));
  return { strategy_used: "ddp", note: "", points: pts, gpu_hours: 1.0, cost: [{ provider: "Vast.ai", gpu: "RTX 4090", usd_per_hour: 0.35, cost_usd: 0.35, scaled: true }] };
}

export function prediction(id: string, over: Partial<RunPredictionRow> = {}): RunPredictionRow {
  return { run_id: id, gpu: "Tesla T4", gpu_known: true, n_gpus: 2, batch_per_gpu: 48, img_size: 224, n_train: 5000, predicted_s: 120, measured_s: 100, error_pct: 20, predicted_wh: 4, measured_wh: 3.5, kind: "validation (out-of-sample)", throughput: "FLOPs only", skipped: "", notes: [], ...over };
}

export function runPredictions(rows: RunPredictionRow[], running = false): RunPredictions {
  return { rows, done: rows.length, total: rows.length, running };
}

export function benchmark(): BenchmarkView {
  return {
    id: "benchmark_04062026_173251",
    model: "vit_base_patch16_224",
    gpu: "Tesla T4",
    vram_gb: 15,
    free_vram_gb: 14.5,
    params_m: 85.8,
    sentence: "vit_base on T4, measured: up to 71 img/s.",
    best_img_s: 71,
    fastest_epoch_min: 68,
    max_batch: 32,
    bound: "compute",
    rows: [
      { batch: 16, trace: "off", img_s_train: 40, img_s_eval: 100, peak_vram_gb: 3, oom: false, epoch_min: 110 },
      { batch: 32, trace: "off", img_s_train: 71, img_s_eval: 210, peak_vram_gb: 5, oom: false, epoch_min: 68 },
      { batch: 64, trace: "off", img_s_train: null, img_s_eval: null, peak_vram_gb: null, oom: true, epoch_min: null },
    ],
    precision: { fp32_img_s: 71, tc_img_s: 270, tc_precision: "amp", speedup: 3.8 },
    ddp: [{ n_gpus: 2, global_batch: 64, speedup: 1.9, efficiency_pct: 95, bottleneck: "compute", train_epoch_min: 30, total_h: 1.1 }],
    details: ["Disk: ssd, NFS no, 500 MB/s"],
    epochs: 30,
    gpu_hours: 34,
    cost: [{ provider: "Vast.ai", gpu: "RTX 4090", usd_per_hour: 0.35, cost_usd: 12, scaled: true }],
  };
}
