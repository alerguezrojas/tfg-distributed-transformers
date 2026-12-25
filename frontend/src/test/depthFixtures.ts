import type { DepthEpoch, DepthView } from "../lib/api";

/** Four images of three classes in a network of three blocks, at epochs 1 and 4. */
export function depthView(over: Partial<DepthView> = {}): DepthView {
  const epoch = (e: number, block: number[], settled: number[], half: number): DepthEpoch => ({
    epoch: e, block, settled, half, right: [0.25, 0.5, 0.75], near: [0.3, 0.5, 0.8], correct: [true, true, false, true],
  });
  return {
    available: true, task: "multiclass", groups: ["a", "b", "c", "multiple", "none"], group: [0, 0, 1, 2], k: 10, chance: 0.33, notes: [],
    blocks: ["backbone.blocks.0", "backbone.blocks.1", "backbone.blocks.2"],
    epochs: [epoch(1, [3, 3, 3, 3], [0, 0, 1], 3), epoch(4, [2, 2, 3, 3], [0, 0.5, 1], 2)],
    ...over,
  };
}
