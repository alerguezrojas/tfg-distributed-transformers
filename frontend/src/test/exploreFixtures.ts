import type { DownloadState, ExploreDataset, ExploreDatasets, ExploreFamilies, ExploreFamily, ExploreModel, ExploreModels } from "../lib/api";

export const absent = (total = 35_461_855): DownloadState => ({ state: "absent", done: 0, total, error: "" });

export function dataset(over: Partial<ExploreDataset> = {}): ExploreDataset {
  return {
    name: "medmnist_blood",
    headline: "17,092 blood cells of 8 kinds",
    reason: "Eight kinds of cell that differ in shape and colour",
    task: "multiclass",
    ordinal: false,
    n_classes: 8,
    n_images: 17092,
    license: "CC BY 4.0",
    source: "MedMNIST",
    url: "https://medmnist.com",
    config: "configs/medmnist_blood_local.yaml",
    pictures: 4,
    download: absent(),
    ...over,
  };
}

export function exploreDatasets(datasets = [dataset()], folder = true): ExploreDatasets {
  return { folder, shelves: [{ key: "quick", title: "Quick to train", note: "Few images", datasets }] };
}

export function network(over: Partial<ExploreModel> = {}): ExploreModel {
  return {
    name: "edgenext_small.usi_in1k",
    family: "edgenext",
    family_label: "EdgeNeXt",
    idea: "Convolution with a little attention, meant for phones",
    reason: "",
    params_m: 5.6,
    top1: 81.1,
    top1_px: 256,
    img_size: 256,
    resize_to: null,
    license: "mit",
    non_commercial: false,
    created: "2023-04-23",
    checked: true,
    url: "https://huggingface.co/timm/edgenext_small.usi_in1k",
    downloads: 4321,
    outline: [{ blocks: 3, grid: 64, channels: 48, attention: false }, { blocks: 1, grid: 32, channels: 96, attention: true }],
    download: absent(22_000_000),
    ...over,
  };
}

export function exploreModels(models = [network()]): ExploreModels {
  return {
    built: "2026-12-22",
    total: 1692,
    shelves: [{ key: "small", title: "Small and good", note: "Under 10 million", models }],
    points: [
      { name: "edgenext_small.usi_in1k", params_m: 5.6, top1: 81.1 },
      { name: "resnet18.a1_in1k", params_m: 11.7, top1: 71.5 },
      { name: "test_vit.r160_in1k", params_m: 0.4, top1: 48.2 },
      { name: "vit_base_patch16_224.augreg2_in21k_ft_in1k", params_m: 86.6, top1: 85.1 },
    ],
    reference: { name: "vit_base_patch16_224.augreg2_in21k_ft_in1k", params_m: 86.6, top1: 85.1 },
  };
}

export function family(over: Partial<ExploreFamily> = {}): ExploreFamily {
  return {
    key: "vision_transformer", label: "ViT", idea: "Attention among all the patches in every block", n_models: 244, n_runs: 3, downloads: 9000,
    params_m: [5.7, 1100], top1: 89.4, face: "vit_small_patch16_224.augreg_in1k", outline: [{ blocks: 12, grid: 14, channels: 384, attention: true }], ...over,
  };
}

/** A transformer, a convolutional network, one that joins both and one that cannot be drawn. */
export function exploreFamilies(): ExploreFamilies {
  const conv = { grid: 56, channels: 256, attention: false };
  return {
    built: "2026-12-24", total: 1692,
    families: [
      family(),
      family({ key: "resnet", label: "ResNet", idea: "The classic convolutional network", downloads: 8000, top1: 87.3, n_runs: 0, outline: [{ ...conv, blocks: 16 }] }),
      family({ key: "maxxvit", label: "CoAtNet, MaxViT", idea: "Convolution first and attention last", downloads: 10, top1: 88.5, outline: [{ ...conv, blocks: 5 }, { blocks: 9, grid: 14, channels: 384, attention: true }] }),
      family({ key: "crossvit", label: "CrossViT", idea: "Two ViTs that look at each other", downloads: 5, top1: null, outline: [] }),
    ],
  };
}
