import type { CompareView, SpeedupView } from "../lib/api";

/** Three PANDA runs: two seeds of a ViT-B (averaged into one series) and a Swin-T, ranked on QWK. */
export function compareView(over: Partial<CompareView> = {}): CompareView {
  const col = (key: string, o: Partial<CompareView["table"]["columns"][number]> = {}) => ({
    key,
    label: key,
    result: false,
    identical: false,
    empty: false,
    best: [] as number[],
    ...o,
  });
  return {
    dataset: "panda",
    metric_name: "QWK",
    test_metric_name: "QWK",
    can_aggregate: true,
    aggregated: true,
    runs: [
      { id: "r1", started: "29 Nov 10:00", model: "vit_base_patch16_224.augreg2_in21k_ft_in1k", parts: ["ddp", "AMP", "512 px"], dataset: "panda", env: "kaggle", mode: "ddp", precision: "amp", state: "completed", state_label: "Finished" },
      { id: "r2", started: "29 Nov 11:00", model: "vit_base_patch16_224.augreg2_in21k_ft_in1k", parts: ["ddp", "AMP", "seed 43", "512 px"], dataset: "panda", env: "kaggle", mode: "ddp", precision: "amp", state: "completed", state_label: "Finished" },
      { id: "r3", started: "29 Nov 12:00", model: "swin_tiny_patch4_window7_224", parts: ["AMP", "512 px"], dataset: "panda", env: "verode", mode: "single", precision: "amp", state: "completed", state_label: "Finished" },
    ],
    series: [
      { run_ids: ["r1", "r2"], n: 2, seeds: [42, 43], parts: ["ddp", "AMP", "512 px"], model: "vit_base_patch16_224.augreg2_in21k_ft_in1k", started: "", label: "vit_base ×2" },
      { run_ids: ["r3"], n: 1, seeds: [42], parts: ["AMP", "512 px"], model: "swin_tiny_patch4_window7_224", started: "29 Nov 12:00", label: "swin" },
    ],
    headline: {
      text: "vit_base leads on validation QWK by 0.020 over swin.",
      template: "{s0} leads on validation QWK by 0.020 over {s1}. No paired test predictions to tell whether the gap is real.",
      basis: "validation",
      paired: null,
    },
    table: {
      columns: [
        col("Run", { result: true }),
        col("Status", { identical: true }),
        col("Env"),
        col("Dataset", { identical: true }),
        col("Best val QWK", { result: true, best: [0] }),
        col("Test QWK", { result: true, empty: true }),
        col("Train time", { result: true, best: [1] }),
        col("Model"),
        col("Batch", { identical: true }),
      ],
      rows: [
        ["vit_base, ddp, AMP, 512 px ×2", "Finished", "kaggle", "panda", "0.826 ± 0.002", "-", "1 h 20 min (mean)", "vit_base.augreg2_in21k_ft_in1k", "16"],
        ["swin_tiny, AMP, 512 px", "Finished", "verode", "panda", "0.806", "-", "52 min", "swin_tiny_patch4_window7_224", "16"],
      ],
    },
    metrics: [
      { name: "QWK", values: [0.826, 0.806], best: 0 },
      { name: "F1", values: [0.61, 0.64], best: 1 },
    ],
    curve_sets: [
      {
        key: "val_qwk",
        label: "Validation QWK",
        higher_is_better: true,
        curves: [
          { series: 0, epochs: [1, 2, 3], mean: [0.5, 0.7, 0.8], std: [0.01, 0.02, 0.01], n: [2, 2, 2] },
          { series: 1, epochs: [1, 2, 3], mean: [0.55, 0.65, 0.75], std: null, n: null },
        ],
      },
      {
        key: "val_loss",
        label: "Validation loss",
        higher_is_better: false,
        curves: [
          { series: 0, epochs: [1, 2, 3], mean: [1.0, 0.8, 0.7], std: [0.1, 0.1, 0.1], n: [2, 2, 2] },
          { series: 1, epochs: [1, 2, 3], mean: [1.1, 0.9, 0.8], std: null, n: null },
        ],
      },
    ],
    energy: [
      { run_id: "r1", train_wh: 100, eval_wh: 20 },
      { run_id: "r3", train_wh: 40, eval_wh: 10 },
    ],
    perclass: {
      classes: ["ISUP 0", "ISUP 1", "ISUP 2"],
      run_ids: ["r1", "r3"],
      f1: [
        [0.9, 0.85],
        [0.6, 0.5],
        [0.0, 0.0],
      ],
      never_detected: ["ISUP 2"],
    },
    diff: {
      config: [
        { key: "data.image_size", values: ["512", "768", "512"], unset: [false, false, false] },
        { key: "training.grad_accum_steps", values: ["2", null, null], unset: [false, true, false] },
      ],
      environment: [{ key: "git_commit", values: ["3ce77b0", "4f8f5eb", "4f8f5eb"], unset: [false, false, false] }],
      config_same: [{ key: "training.lr", values: ["0.0001", "0.0001", "0.0001"], unset: [false, false, false] }],
      environment_same: [{ key: "python", values: ["3.12.13", "3.12.13", "3.12.13"], unset: [false, false, false] }],
      config_single: [],
      environment_single: [{ key: "git_dirty", values: ["true", null, null], unset: [false, false, false] }],
      paths: [{ key: "checkpoint.dir", values: ["~/a/ckpt", "~/b/ckpt", "~/c/ckpt"], unset: [false, false, false] }],
    },
    ...over,
  };
}

export function speedupView(over: Partial<SpeedupView> = {}): SpeedupView {
  return {
    available: true,
    reason: null,
    excluded: 0,
    baseline_id: "r3",
    candidates: ["r1", "r3"],
    rows: [
      { run_id: "r3", mean_epoch_s: 600, speedup: 1, baseline: true, notes: [] },
      { run_id: "r1", mean_epoch_s: 360, speedup: 1.6667, baseline: false, notes: ["different model, not directly comparable", "83% of ideal 2x"] },
    ],
    notes: [],
    prediction: null,
    scaling: { workers: [1, 2, 4, 8], theoretical_min: [10, 5, 2.5, 1.25], points: [{ run_id: "r1", workers: 2, epoch_min: 6 }] },
    ...over,
  };
}
