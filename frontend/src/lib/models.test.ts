import { describe, expect, it } from "vitest";
import { catalog, swinView } from "../test/modelFixtures";
import { CHANNEL_SCALE, GRID_SCALE, axisLabels, columns, depthOf, doublings, fmtShort, logAxis, logPos, modelHref, ordered, seenShare, valueAxis } from "./models";
import { modelName } from "./names";

describe("silhouette of a network", () => {
  it("has a column per block, numbered along the whole network, and one for the stem", () => {
    const cols = columns(swinView().stages);
    expect(cols).toHaveLength(13);
    expect(cols[0]).toMatchObject({ block: null, grid: 56 });
    expect(cols.filter((c) => c.block).map((c) => c.block)).toEqual(Array.from({ length: 12 }, (_, i) => i + 1));
    expect(cols.at(-1)).toMatchObject({ block: 12, grid: 7, channels: 768 });
    expect(depthOf(swinView().stages)).toBe(12);
  });

  it("grows the same with every doubling and stays inside the figure", () => {
    const step = doublings(16, GRID_SCALE) - doublings(8, GRID_SCALE);
    expect(doublings(64, GRID_SCALE) - doublings(32, GRID_SCALE)).toBeCloseTo(step);
    expect(doublings(4096, CHANNEL_SCALE)).toBe(1);
    expect(doublings(1, CHANNEL_SCALE)).toBe(0);
  });
});

describe("figures", () => {
  it("turns a box into the share of the image", () => {
    expect(seenShare([0, 0, 224, 224], 224)).toBe(1);
    expect(seenShare([84, 84, 196, 196], 224)).toBeCloseTo(0.25);
  });

  it("puts the values on a log axis of powers of ten", () => {
    const axis = logAxis([4.01, 27.5, 631]);
    expect(axis).toEqual({ lo: 1, hi: 1000, ticks: [1, 10, 100, 1000] });
    expect(logPos(10, axis.lo, axis.hi)).toBeCloseTo(1 / 3);
    expect(axisLabels([0.1, 1, 10, 100, 1000])).toEqual([0.1, 10, 1000]);
  });

  it("never leaves the axis of a comparison empty", () => {
    const { lo, hi } = valueAxis([0.8]);
    expect(hi).toBeGreaterThan(lo);
  });

  it("writes three figures", () => {
    expect([0.384, 4.01, 85.8, 303.3].map(fmtShort)).toEqual(["0.38", "4.01", "85.8", "303"]);
  });
});

it("orders the catalogue by size without touching the original", () => {
  const rows = catalog().models;
  expect(ordered(rows, "params").map((r) => r.id)).toEqual(["matvit_small_patch16_224", "swin_tiny_patch4_window7_224", "vit_base_patch16_224"]);
  expect(ordered(rows, "family")).toEqual(rows);
});

it("names and links the networks that do not come from timm", () => {
  expect(modelName("matvit_small_patch16_224")).toBe("MatViT-S/16");
  expect(modelName("ijepa_vith14_1k")).toBe("I-JEPA ViT-H/14");
  expect(modelHref("a/b")).toBe("/models/a%2Fb");
});
