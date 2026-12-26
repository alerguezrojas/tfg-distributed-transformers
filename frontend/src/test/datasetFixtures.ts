import type { DatasetRow, DatasetView, WorthMachine } from "../lib/api";

const ISUP = ["ISUP 0", "ISUP 1", "ISUP 2", "ISUP 3", "ISUP 4", "ISUP 5"];

/** PANDA as the server describes it when the data is on this machine. */
export function pandaView(over: Partial<DatasetView> = {}): DatasetView {
  return {
    name: "panda",
    headline: "10,616 prostate biopsies graded in 6 ISUP grades",
    task: "multiclass",
    ordinal: true,
    classes: ISUP,
    in_channels: 3,
    unit: "biopsies",
    sizes: { train: 7433, val: 1593, test: 1590 },
    origin: null,
    size_source: "metadata",
    external: false,
    facts: [
      { key: "task", label: "Task", value: "Multiclass, ordered classes" },
      { key: "metric", label: "Main metric", value: "Quadratic weighted kappa" },
      { key: "loss", label: "Loss", value: "CE, or CE + EMD for ordered classes" },
      { key: "providers", label: "Hospitals", value: "Radboud, Karolinska" },
      { key: "input", label: "Model input", value: "512 x 512 px by default, 3 channels" },
      { key: "license", label: "License", value: "CC BY-NC-SA 4.0" },
      { key: "machine", label: "On this machine", value: "Yes, in profile local" },
    ],
    links: [{ label: "Original source", url: "https://doi.org/10.1038/s41591-021-01620-2" }],
    data: { present: true, images: true, key: "panda", profile: "local", path: "/data/panda", hint: "" },
    distribution: {
      source: "metadata",
      source_text: "Counted on the files of this machine (train.csv, splits.csv).",
      approximate: false,
      classes: ISUP,
      splits: [
        { split: "train", n: 7433, counts: [2025, 1866, 940, 870, 875, 857], ratio: 2.36, largest: "ISUP 0", smallest: "ISUP 5", providers: { karolinska: 3821, radboud: 3612 }, reading: "The largest class, ISUP 0 (2,025), has 2.4 times the samples of the smallest, ISUP 5 (857)." },
        { split: "val", n: 1593, counts: [434, 400, 201, 187, 187, 184], ratio: 2.36, largest: "ISUP 0", smallest: "ISUP 5", providers: {}, reading: "The largest class, ISUP 0 (434), has 2.4 times the samples of the smallest, ISUP 5 (184)." },
      ],
    },
    copies: {
      reading: "At least 5.5% of test and 6.0% of validation has a copy in train: getting those right is partly memory.",
      groups: 465,
      different_label: 3,
      splits: [
        { split: "train", n: 7433, copies: 650, in_train: null },
        { split: "val", n: 1593, copies: 130, in_train: 95 },
        { split: "test", n: 1590, copies: 156, in_train: 87 },
      ],
    },
    examples: {
      available: true,
      hint: "One mosaic per grade.",
      items: ISUP.map((label, index) => ({ index, label, note: index === 2 ? "radboud, Gleason 3+4" : null, labels: [] })),
    },
    runs: {
      metric_name: "QWK",
      primary: true,
      n_runs: 113,
      n_scored: 111,
      n_without_metric: 2,
      near: 0.02,
      worth: [],
      best: [
        { run_id: "29112026_164316", title: "vit_base, AMP (29 Nov 16:43)", model: "vit_base_patch16_224", started_at: "2026-11-29T16:43:16", best_val: 0.862, test: 0.84, state: "completed", state_label: "Finished" },
        { run_id: "29112026_114300", title: "swin_tiny, AMP (29 Nov 11:43)", model: "swin_tiny_patch4_window7_224", started_at: "2026-11-29T11:43:00", best_val: 0.854, test: null, state: "early_stopped", state_label: "Early stopped" },
      ],
    },
    ...over,
  };
}

/** A multi-label dataset that is not on this machine and has no runs. */
export function chestAbsent(): DatasetView {
  const classes = ["atelectasis", "cardiomegaly"];
  return pandaView({
    name: "medmnist_chest",
    headline: "112,120 chest X-rays with 14 findings, several per image",
    task: "multilabel",
    ordinal: false,
    classes,
    sizes: { train: 78468, val: 11219, test: 22433 },
    size_source: "reference",
    data: { present: false, images: false, key: "medmnist", profile: null, path: null, hint: "The data is not on this machine. Set `data_roots.medmnist` in a machine profile." },
    distribution: { source: "none", source_text: "No figures: the data is not on this machine and no run of this dataset left its class counts.", approximate: false, classes, splits: [] },
    examples: { available: false, hint: "The data is not on this machine. Set `data_roots.medmnist` in a machine profile.", items: [] },
    copies: null,
    runs: { metric_name: null, primary: false, n_runs: 0, n_scored: 0, n_without_metric: 0, best: [], near: 0.02, worth: [] },
    facts: [{ key: "machine", label: "On this machine", value: "No" }],
    links: [],
  });
}

export function datasetRows(): DatasetRow[] {
  const sizes = { train: 7433, val: 1593, test: 1590 };
  return [
    { name: "bigearthnet", headline: "480,038 Sentinel-2 patches labelled with 19 CORINE land-cover classes", task: "multilabel", ordinal: false, n_classes: 19, in_channels: 3, sizes: { train: 237871, val: 122342, test: 119825 }, total: 480038, size_source: "metadata", unit: "patches", metric_name: "F1", external: false, downloadable: false, present: true, n_runs: 53, best: { run_id: "27052026_210223", title: "vit_base (27 May)", model: "vit_base_patch16_224", metric_name: "F1", best_val: 0.6816, test: null, primary: true, n_runs: 53, n_without_metric: 0 } },
    { name: "medmnist_chest", headline: "112,120 chest X-rays with 14 findings, several per image", task: "multilabel", ordinal: false, n_classes: 14, in_channels: 1, sizes: { train: 78468, val: 11219, test: 22433 }, total: 112120, size_source: "reference", unit: "images", metric_name: "AUC", external: false, downloadable: false, present: false, n_runs: 0, best: null },
    { name: "panda", headline: "10,616 prostate biopsies graded in 6 ISUP grades", task: "multiclass", ordinal: true, n_classes: 6, in_channels: 3, sizes, total: 10616, size_source: "metadata", unit: "biopsies", metric_name: "QWK", external: false, downloadable: false, present: true, n_runs: 113, best: { run_id: "29112026_164316", title: "vit_base (29 Nov)", model: "vit_base_patch16_224", metric_name: "QWK", best_val: 0.862, test: 0.84, primary: true, n_runs: 111, n_without_metric: 0 } },
    { name: "sicapv2", headline: "155 prostate slides graded in 6 ISUP grades, for external validation", task: "multiclass", ordinal: true, n_classes: 6, in_channels: 3, sizes: { train: null, val: null, test: 155 }, total: 155, size_source: "metadata", unit: "slides", metric_name: "QWK", external: true, downloadable: false, present: true, n_runs: 0, best: null },
  ];
}

/** Four runs of a machine: the last one gets a little further than the second and takes ten times longer. */
export function worthMachine(over: Partial<WorthMachine> = {}): WorthMachine {
  const run = (run_id: string, model: string, seconds: number, value: number, edge: boolean) => ({ run_id, title: `${model} · AMP`, model, seconds, value, edge });
  return {
    env: "verode", best: "w4", enough: "w2",
    runs: [run("w1", "vit_tiny_patch16_224", 90, 0.7, true), run("w2", "vit_small_patch16_224", 600, 0.84, true), run("w3", "resnet18", 900, 0.8, false), run("w4", "vit_base_patch16_224", 6000, 0.855, true)],
    ...over,
  };
}
