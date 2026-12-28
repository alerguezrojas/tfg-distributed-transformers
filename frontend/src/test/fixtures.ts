import type { CaseSet, ClassReport, EpochMap, LayerStudy, LayerHeatmap, RunAlerts, RunDetail, RunLayers, RunLog, RunRow, TrainingView } from "../lib/api";

const GRADES = ["ISUP 0", "ISUP 1", "ISUP 2"];

/** Four cases of a three-grade ordered task: two right, one a grade off (doubtful), one two off. */
export function caseSet(over: Partial<CaseSet> = {}): CaseSet {
  return {
    available: true,
    epoch: 3,
    epochs: [1, 2, 3],
    classes: GRADES,
    ordinal: true,
    image_source: "dataset",
    cases: [
      { index: 0, sample_id: "00a7fb880dc1", label: 2, pred: 2, probs: [0, 0.001, 0.999], detail: "Gleason 4+3", provider: "Radboud", has_cam: true },
      { index: 1, label: 0, pred: 0, probs: [1, 0, 0], has_cam: true },
      { index: 2, label: 1, pred: 2, probs: [0, 0.45, 0.55], detail: "Gleason 3+4", provider: "Karolinska", has_cam: true },
      { index: 3, label: 0, pred: 2, probs: [0.1, 0, 0.9], has_cam: false },
    ],
    ...over,
  };
}

export function classReport(over: Partial<ClassReport> = {}): ClassReport {
  return {
    available: true,
    epoch: 3,
    epochs: [1, 2, 3],
    classes: GRADES,
    ordinal: true,
    confusion: [
      [8, 1, 1],
      [2, 5, 3],
      [0, 2, 8],
    ],
    support: [10, 10, 10],
    recall: [0.8, 0.5, 0.8],
    exact: 0.7,
    within_one: 0.9,
    first: { epoch: 1, exact: 0.5, within_one: 0.8 },
    ...over,
  };
}

export function runRow(over: Partial<RunRow> = {}): RunRow {
  return {
    id: "01122026_100000",
    title: "vit_tiny, AMP (1 Dec 10:00)",
    started_at: "2026-12-01T10:00:00",
    dataset: "medmnist_breast",
    env: "local",
    mode: "single",
    model: "vit_tiny_patch16_224",
    precision: "amp",
    state: "completed",
    state_label: "Finished",
    tone: "ok",
    verdict: "Finished in 2 min. Best val AUC 0.915.",
    note: "",
    note_level: "",
    metric_name: "AUC",
    best_val: 0.915,
    test: null,
    duration_s: 120,
    energy_kwh: null,
    epochs_done: 3,
    planned_epochs: 3,
    curve: [0.8, 0.915, 0.9],
    tags: [],
    user_note: "",
    ...over,
  };
}

export const HEATMAP: LayerHeatmap = {
  key: "grad_norm",
  label: "Weight-gradient norm",
  source: "layers",
  log: true,
  unit_range: false,
  how_to_read: "How hard each layer is being pushed.",
  x: [0.5, 1.5, 2.5],
  y: ["blocks.0", "blocks.1"],
  z: [
    [0.1, 0.01, 0.001],
    [0.2, null, 0],
  ],
};

export function runLayers(): RunLayers {
  return {
    run_id: "01122026_100000",
    metrics: [HEATMAP, { ...HEATMAP, key: "weight_norm", label: "Weight norm", log: false }],
  };
}

export function runDetail(): RunDetail {
  return {
    run: runRow(),
    verdict: { headline: "Finished in 2 min. Best val AUC 0.915.", tone: "ok", problems: ["Overfitting since epoch 2", "Update/weight ratio out of range at epoch 3"], problem_levels: ["serious", "info"], best_epoch: 3, best_metric: 0.915, loss_rise_from: 2 },
    metric_name: "AUC",
    metric_long_name: "ROC AUC (macro)",
    command: null,
    settings: [{ name: "training.lr", value: "0.0001" }],
    curves: [
      { epoch: 1, train_loss: 1, val_loss: 1.1, val_metric: 0.6, epoch_time_s: 2 },
      { epoch: 2, train_loss: 0.5, val_loss: 0.6, val_metric: 0.8, epoch_time_s: 2 },
      { epoch: 3, train_loss: 0.3, val_loss: 0.7, val_metric: 0.915, epoch_time_s: 2 },
    ],
    val_metrics: [
      { key: "val_auc", label: "AUC", higher_is_better: true, values: [0.6, 0.8, 0.915] },
      { key: "val_acc", label: "Accuracy", higher_is_better: true, values: [0.55, 0.7, 0.8] },
    ],
    devices: [],
    git_commit: null,
    git_dirty: null,
    gpus_used: null,
    has_layers: true,
    has_xray: false,
    has_flow: false,
    has_cloud: false,
    has_depth: false,
    has_sheets: false,
  };
}

export const EPOCH_MAP: EpochMap = {
  key: "grad_norm",
  label: "Weight-gradient norm",
  log: true,
  unit_range: false,
  how_to_read: "How hard each layer is being pushed.",
  change_label: "log10 ratio vs epoch 1",
  epochs: [1, 2, 3],
  omitted_layers: [],
  omitted_note: "",
  layers: ["blocks.0", "blocks.1"],
  values: [
    [0.1, 0.01, 0.001],
    [0.2, null, 0],
  ],
  change: [
    [0, -1, -2],
    [0, null, null],
  ],
};

export function layerStudy(): LayerStudy {
  return {
    run_id: "01122026_100000",
    maps: [EPOCH_MAP, { ...EPOCH_MAP, key: "weight_norm", label: "Weight norm", log: false, change_label: "difference vs epoch 1" }],
    llrd: {
      applicable: true,
      decay: 0.75,
      blocks: ["blocks.0", "blocks.1", "blocks.2"],
      measured: [-3, -2.9, -2.8],
      schedule: [-3, -2.9, -2.8],
      slope: 0.1,
      expected: 0.125,
      fraction: 0.8,
      r2: 0.99,
      sentence: "Step size follows 80% of the LLRD schedule (R\u00b2 0.99).",
    },
    readings: [
      { code: "min_rank", level: "warning", message: "Lowest effective rank at the end: 0.03.", value: 0.03 },
      { code: "min_entropy", level: "info", message: "Lowest mean attention entropy: 0.50.", value: 0.5 },
    ],
  };
}

export function runAlerts(): RunAlerts {
  return {
    run_id: "01122026_100000",
    summary: ["Gradient spikes from epoch 2"],
    n_critical: 0,
    n_warning: 1,
    kept: 500,
    alerts: [
      { time: "2026-12-01T10:00:00+00:00", level: "warning", code: "grad_explosion", group: "total", epoch: 2, batch: 7, value: 9.5, threshold: 3, message: "Gradient norm spike" },
    ],
  };
}

/** A finished run with per-epoch pace and system samples of one GPU, but no per-batch events. */
export function trainingView(over: Partial<TrainingView> = {}): TrainingView {
  return {
    run_id: "01122026_100000",
    live: false,
    curves: { available: true, needs: "No epoch has finished yet.", epochs: [1, 2, 3], lr: null },
    pace: {
      available: true,
      needs: "Needs an epoch time or --layers batch-monitor.",
      epochs: { epochs: [1, 2, 3], time_s: [11, 12, 13], samples_per_s: [100, 200, 300], data_wait_frac: [0.05, 0.05, 0.05] },
      batches: null,
      kpis: { mean_samples_per_s: 200, data_wait_frac: 0.05, median_step_ms: null, p95_step_ms: null },
      diagnosis: { level: "ok", text: "Compute-bound: only 5% of the time is spent waiting for data. The GPU is the limit, as it should be." },
      batch_hint: "Per batch: needs --layers batch-monitor.",
    },
    system: {
      available: true,
      needs: "Needs --trace with monitor.system_interval_s above 0.",
      n_samples: 3,
      thinned: false,
      unsampled_s: 0,
      gpus: [{ index: 0, name: "Tesla V100", mem_total_mb: 1000, t_s: [0, 2, 4], util_pct: [10, 20, 30], mem_used_mb: [100, 200, 300], power_w: [100, 100, 100], temp_c: [50, 50, 50] }],
      summary: [{ index: 0, name: "Tesla V100", util_mean_pct: 20, util_peak_pct: 30, mem_mean_mb: 200, mem_peak_mb: 300, power_mean_w: 100, power_peak_w: 100, temp_peak_c: 50, energy_wh: 0.11 }],
      total_energy_wh: 0.11,
      mean_total_power_w: 100,
      host: { t_s: [0, 2, 4], cpu_pct: [10, 10, 10], ram_used_pct: [20, 20, 20], proc_cpu_pct: [null, null, null], proc_rss_mb: [2000, 2000, 2000] },
    },
    ...over,
  };
}

export const NO_SYSTEM: TrainingView["system"] = {
  available: false,
  needs: "Needs --trace with monitor.system_interval_s above 0.",
  n_samples: 0,
  thinned: false,
  unsampled_s: 0,
  gpus: [],
  summary: [],
  total_energy_wh: null,
  mean_total_power_w: null,
  host: null,
};

export function runLog(over: Partial<RunLog> = {}): RunLog {
  return {
    available: true,
    name: "train_01122026_100000.log",
    note: "",
    lines: ["Iniciando entrenamiento", "Epoch 1/3 loss 0.9", "WARNING gradiente EXPLODE en blocks.0", "Epoch 2/3 loss 0.5"],
    first_line: 1,
    total_lines: 4,
    truncated: false,
    size_bytes: 120,
    anomalies: ["WARNING gradiente EXPLODE en blocks.0"],
    n_anomalies: 1,
    ...over,
  };
}
