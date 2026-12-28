import type { CloudView, DatasetMap, DuelView, ReliefView, SheetsView } from "../lib/api";

const blob = (shape: number[], v: number[]) => ({ shape, dtype: "f4" as const, data: btoa(String.fromCharCode(...new Uint8Array(Float32Array.from(v).buffer))) });

/** Four images of three classes at epochs 1 and 4. */
export function cloudView(over: Partial<CloudView> = {}): CloudView {
  const epoch = (e: number, share: number[], pred: number[]) => ({
    epoch: e, xyz: blob([4, 3], [0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, -4]), kept: 0.5, share: blob([4], share), score: share.reduce((a, b) => a + b) / 4,
    pred, correct: pred.map((p, i) => p === [0, 0, 1, 2][i]), mixed: [{ group: 2, other: 1, share: 0.4, chance: 0.25 }],
  });
  return {
    available: true, task: "multiclass", groups: ["a", "b", "c", "multiple", "none"], k: 10, chance: 0.33, ordered: false,
    pos: [3, 5, 7, 9], labels: [[0], [0], [1], [2]], notes: [],
    epochs: [epoch(1, [0, 0.1, 0.5, 0.05], [0, 1, 1, 1]), epoch(4, [0.1, 0, 0.9, 0.05], [0, 0, 1, 1])],
    ...over,
  };
}

const images = { available: true, task: "multiclass", groups: ["a", "b", "c", "multiple", "none"], k: 10, ordered: false, pos: [3, 5, 7, 9], labels: [[0], [0], [1], [2]], notes: [] };

/** The same images after each of two blocks, before training and at epoch 2. */
export function sheetsView(over: Partial<SheetsView> = {}): SheetsView {
  const epoch = (e: number, score: number[], same: number[] | null) => ({
    epoch: e, xy: blob([2, 4, 2], [0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 2, 0, 0, 2, 2, 2]), score, same, kept: [0.4, 0.6], pred: [0, 1, 1, 2], correct: [true, false, true, true],
  });
  return { ...images, blocks: ["blocks.0", "blocks.5"], shown: [1, 6], chance: 0.33, epochs: [epoch(0, [0.4, 0.5], [1, 1]), epoch(2, [0.41, 0.9], [0.98, 0.6])], ...over };
}

/** The same images by their error, before training and at epoch 2. */
export function reliefView(over: Partial<ReliefView> = {}): ReliefView {
  const epoch = (e: number, height: number[], pred: number[], together: number[], alone: number[]) => ({
    epoch: e, height: blob([4], height), around: blob([4], [0.1, 0.2, 0.3, 0.4]), high: height.filter((h) => h >= 0.5).length, pred,
    correct: pred.map((p, i) => p === [0, 0, 1, 2][i]), together, alone,
  });
  return {
    ...images, drawn: 2, kept: 0.7, floor: blob([4, 2], [0, 0, 1, 0, 0, 1, -2, 1]),
    epochs: [epoch(0, [0.6, 0.7, 0.8, 0.9], [2, 2, 2, 0], [0, 1, 2, 3], []), epoch(2, [0.1, 0.75, 0.2, 0.5], [0, 1, 1, 1], [1], [3])], ...over,
  };
}

/** The same images answered by two runs: both, only the first, only the second and neither. */
export function duelView(over: Partial<DuelView> = {}): DuelView {
  const side = (id: string, epoch: number, pred: number[], right: number) => ({
    id, epoch, right, pred, correct: pred.map((p, i) => p === [0, 0, 1, 2][i]), floor: blob([4, 2], [0, 0, 1, 0, 0, 1, -2, 1]), drawn: 3, gathered: 0.3, random: 0.1,
  });
  return {
    ...images, runs: [{ id: "r1", epoch: 4 }, { id: "r2", epoch: 5 }, { id: "r3", epoch: 6 }], sides: [side("r1", 4, [0, 0, 0, 1], 0.5), side("r2", 5, [0, 1, 1, 0], 0.45)],
    lead: blob([4], [0, 0.75, -0.5, 0.25]), who: [0, 1, 2, 3], zones: "yes" as const, whole: true, images: 5400, chance: 0.4, joint: 0.75, joint_chance: 0.01, ahead: [[1, 3], [2]],
    classes: [{ group: 0, images: 2, right: [1, 0.5] }, { group: 1, images: 1, right: [0, 1] }, { group: 2, images: 1, right: [0, 0] }], ...over,
  };
}

/** A dataset of three classes seen before training: four images of train and one of each other split. */
export function datasetMap(over: Partial<DatasetMap> = {}): DatasetMap {
  return {
    network: "vit_small", task: "multiclass", ordered: false, groups: ["a", "b", "c", "multiple", "none"], k: 2, usual: 0.05,
    splits: [{ split: "train", n: 4, total: 400, beyond: null, differs: false }, { split: "val", n: 1, total: 50, beyond: null, differs: false }, { split: "test", n: 1, total: 60, beyond: 0.12, differs: true }],
    split: [0, 0, 0, 0, 1, 2], index: [0, 10, 20, 30, 7, 9], labels: [[0], [0], [1], [2], [1], [2]],
    xyz: blob([6, 3], [0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, -4, 1, 1, 0, 0, 0, 1]), kept: 0.4,
    near: blob([6, 2], [1, 2, 0, 2, 0, 1, 0, 1, 2, 0, 0, 1]), share: blob([6], [0.5, 0.5, 0, 0, 0.5, 0]), guess: [0, 0, 0, 0, 1, 0],
    score: 0.25, chance: 0.33, hard_in: "val", least: 5, copying: 0.73, largest: 0.67,
    classes: [{ group: 2, n: 5, share: 0.1, other: 0, other_share: 0.8 }, { group: 0, n: 9, share: 1, other: null, other_share: 0 }],
    doubtful: [5, 3], n_doubtful: 2, ...over,
  };
}
