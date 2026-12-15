import { describe, expect, it } from "vitest";
import type { EpochMap } from "./api";
import { namedBlocks, blockName, blockStudy, cellShare, describeTravel, rampRgb, SLAB_RAMP, travelOf } from "./blocks";
import { EPOCH_MAP } from "../test/fixtures";

/** An act_rms-like map: block 2 swings, block 1 moves a little, block 0 is flat. */
function actRms(over: Partial<EpochMap> = {}): EpochMap {
  return {
    ...EPOCH_MAP,
    key: "act_rms",
    label: "Activation RMS",
    log: true,
    epochs: [1, 2, 3, 4],
    layers: ["blocks.0", "blocks.1", "blocks.2"],
    values: [
      [0.2, 0.2, 0.2, 0.2],
      [0.3, 0.35, 0.32, 0.3],
      [0.5, 1.0, 0.8, 0.6],
    ],
    ...over,
  };
}

describe("travelOf", () => {
  it("is max - min over the epochs, on the raw values", () => {
    expect(travelOf([0.5, 1.0, 0.8, 0.6])).toBeCloseTo(0.5);
    expect(travelOf([0.2, 0.2])).toBe(0);
  });
  it("ignores missing values and needs at least two", () => {
    expect(travelOf([null, 0.4, null, 0.9])).toBeCloseTo(0.5);
    expect(travelOf([0.4, null])).toBe(0);
    expect(travelOf([])).toBe(0);
  });
});

describe("blockStudy", () => {
  it("names the blocks and normalises the travel to the largest one", () => {
    const s = blockStudy(actRms())!;
    expect(s.rows.map((r) => r.name)).toEqual(["Block 1", "Block 2", "Block 3"]);
    expect(s.rows.map((r) => Number(r.share.toFixed(2)))).toEqual([0, 0.1, 1]);
    expect(s.maxTravel).toBeCloseTo(0.5);
    expect(s.max).toBe(1.0);
  });

  it("finds the epoch of each block's peak", () => {
    const s = blockStudy(actRms())!;
    expect(s.rows.map((r) => r.peakEpoch)).toEqual([1, 2, 2]);
  });

  it("is null when there is nothing to draw", () => {
    expect(blockStudy(undefined)).toBeNull();
    expect(blockStudy(actRms({ layers: [], values: [] }))).toBeNull();
    expect(blockStudy(actRms({ values: [[null], [null], [null]] }))).toBeNull();
  });

  it("gives a flat run no travel at all", () => {
    const s = blockStudy(actRms({ values: [[0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]] }))!;
    expect(s.maxTravel).toBe(0);
    expect(s.rows.every((r) => r.share === 0)).toBe(true);
    expect(describeTravel(s)).toBe("No block's activation RMS changed during the run.");
  });
});

describe("cellShare and the colour ramp", () => {
  it("scales a cell to the run's maximum and clamps", () => {
    expect(cellShare(0.5, 1)).toBe(0.5);
    expect(cellShare(2, 1)).toBe(1);
    expect(cellShare(null, 1)).toBe(0);
  });
  it("interpolates between the stops", () => {
    expect(rampRgb(SLAB_RAMP, 0)).toBe("rgb(38,28,24)");
    expect(rampRgb(SLAB_RAMP, 1)).toBe("rgb(255,250,226)");
    expect(rampRgb(SLAB_RAMP, 1 / 4)).toBe("rgb(140,58,44)");
  });
});

describe("blockName", () => {
  it("shortens blocks.N and keeps any other layer", () => {
    expect(blockName("blocks.11")).toBe("Block 12");
    expect(blockName("layers.0")).toBe("layers.0");
  });
});

describe("describeTravel", () => {
  it("names the blocks that move most with their peak, and the ones that barely move", () => {
    const text = describeTravel(blockStudy(actRms())!);
    expect(text).toContain("Block 3 swings the most, peaking at epoch 2");
    expect(text).toContain("Blocks 1 and 2 barely move.");
  });

  it("writes ranges for many calm blocks and lists the runners-up", () => {
    const layers = Array.from({ length: 12 }, (_, i) => `blocks.${i}`);
    const values = layers.map((_, i) => (i === 11 ? [0.5, 1, 0.9] : i === 10 ? [0.4, 0.8, 0.5] : [0.3, 0.3, 0.3]));
    const text = describeTravel(blockStudy(actRms({ layers, values, epochs: [1, 2, 3] }))!);
    expect(text).toContain("Block 12 swings the most, peaking at epoch 2; block 11 follows, peaking at epoch 2.");
    expect(text).toContain("Blocks 1 to 10 barely move.");
  });
});

describe("blocks named by the server", () => {
  it("counts them from one and leaves the path of a module alone", () => {
    expect(namedBlocks("0.34 of the maximum in blocks.0.")).toBe("0.34 of the maximum in block 1.");
    expect(namedBlocks("blocks.11.attn.qkv is dead")).toBe("blocks.11.attn.qkv is dead");
    expect(namedBlocks("0.55 in layers.2.blocks.5.")).toBe("0.55 in layers.2.blocks.5."); // Swin: by stage
    expect(namedBlocks("backbone.blocks.0 exploded")).toBe("block 1 exploded");
    expect(blockName("cls_attn_blocks.1")).toBe("Class attention 2");
    expect(namedBlocks("nothing to name")).toBe("nothing to name");
  });
});
