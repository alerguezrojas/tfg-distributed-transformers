import type { HubDataset, HubDetail, HubTraining } from "../lib/api";

export function hubDataset(over: Partial<HubDataset> = {}): HubDataset {
  return {
    id: "ana/flowers", description: "Photos of flowers.", downloads: 5081, likes: 21, license: "cc-by-nc-4.0", non_commercial: true,
    at_least: 1000, at_most: 10_000, gated: false, classification: true, updated: "2026-01-02", url: "https://huggingface.co/datasets/ana/flowers", ...over,
  };
}

export function hubDetail(over: Partial<HubDetail> = {}): HubDetail {
  return {
    dataset: hubDataset(), fit: "labelled", note: "Each image comes with its class.", config: "main", configs: 1, split: "train",
    splits: [{ name: "train", images: 1200 }, { name: "test", images: 40 }], bytes: 346_573_740, width: [200, 640], partial: false,
    labels: [{ column: "label", multi: false, declared: true, n_classes: 2, classes: [{ name: "rose", count: 300 }, { name: "tulip", count: 900 }] }], ...over,
  };
}

/** What the server says of training with ``ana/flowers``. */
export function hubTraining(over: Partial<HubTraining> = {}): HubTraining {
  return {
    target: "ana/flowers:label", name: "hf_ana_flowers", config: "configs/hf_ana_flowers.local.yaml", why_not: "", made: ["val"],
    grouped_by: "", partial: false, download: { state: "absent", total: 346_573_740, done: 0, error: "", job_id: null }, ...over,
  };
}
