import type { CloudView } from "../lib/api";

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
