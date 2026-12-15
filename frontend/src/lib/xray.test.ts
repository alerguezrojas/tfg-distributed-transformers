import { describe, expect, it } from "vitest";
import { xrayStep } from "../test/xrayFixtures";
import {
  isNotComparable, barWidth, binEdges, byTime, cellAt, cellBox, cellOf, clampInt, fmtMs, fmtShare, fmtPlain, fmtSmallShare, isTinyShare, fmtStat, groupByBlock, heatPixels, histBars,
  histPath, defaultScale, hasScaleChoice, isLayer, isScaleMode, layerMax, mapRange, layersAvailable, maxForward, maxOf, nearestQuery, nextBlock, outsideShare, peakOf,
  pickEpoch, frameStat, matrixScale, matrixUnit, meanOf, moduleMatrix, partTotals, stepParts, rampGradient, scaleEnds, shortName, unit,
} from "./xray";

const STOPS = ["#000000", "#ffffff"];

describe("scales", () => {
  it("finds the largest value in any nesting and ignores what is not finite", () => {
    expect(maxOf([[[1, 5], [2]], [[3, Number.NaN, Infinity]]])).toBe(5);
    expect(maxOf([])).toBe(0);
    expect(layerMax([[[0.1, 0.4]], [[0.9, 0.2]]])).toBeCloseTo(0.9);
  });

  it("puts a value on 0..max and clips outside it", () => {
    expect(unit(5, 10)).toBeCloseTo(0.5);
    expect(unit(20, 10)).toBe(1);
    expect(unit(-1, 10)).toBe(0);
    expect(unit(3, 0)).toBe(0);
  });

  it("gives the same colour to the same value whatever the block, because the scale is fixed", () => {
    const blocks = [[[0.2, 0.2]], [[0.2, 1.0]]];
    const max = layerMax(blocks);
    expect(Array.from(heatPixels(blocks[0]!, max, STOPS)).slice(0, 4)).toEqual(Array.from(heatPixels(blocks[1]!, max, STOPS)).slice(0, 4));
  });

  it("draws a map as RGBA with more opacity where the value is higher", () => {
    const px = heatPixels([[0, 1]], 1, STOPS, 1, 0.2);
    expect(px).toHaveLength(8);
    expect(Array.from(px.slice(0, 3))).toEqual([0, 0, 0]);
    expect(Array.from(px.slice(4, 7))).toEqual([255, 255, 255]);
    expect(px[3]).toBeLessThan(px[7]!);
    expect(px[7]).toBe(255);
  });

  it("leaves a not comparable cell transparent and out of the peak", () => {
    const px = heatPixels([[null, 1]], 1, STOPS, 1, 1);
    expect([px[3], px[7]]).toEqual([0, 255]);
    expect(peakOf([[null, 2], [null, null]])).toEqual({ row: 0, col: 1, value: 2 });
    expect(peakOf([[null]])).toBeNull();
    expect(isNotComparable([[null, null]])).toBe(true);
    expect(isNotComparable([[null, 0]])).toBe(false);
    expect(isNotComparable([])).toBe(false);
  });

  it("makes an opaque map when floor is 1", () => {
    const px = heatPixels([[0, 0.5]], 1, STOPS, 1, 1);
    expect([px[3], px[7]]).toEqual([255, 255]);
  });

  it("names the ends of the legend and the ramp as a gradient", () => {
    expect(scaleEnds(0.45)).toEqual(["0", "0.45"]);
    expect(rampGradient(STOPS)).toBe("linear-gradient(to right, #000000, #ffffff)");
  });
});

describe("the scale of a map", () => {
  it("puts a value on min..max and keeps 0..max when no minimum is given", () => {
    expect(unit(0.015, 0.02, 0.01)).toBeCloseTo(0.5);
    expect(unit(0.005, 0.02, 0.01)).toBe(0);
    expect(unit(5, 5, 5)).toBe(0);
  });

  it("takes the range of a map without its missing values", () => {
    expect(mapRange([[0.5, null], [0.1, 0.9]])).toEqual({ min: 0.1, max: 0.9 });
    expect(mapRange([[null]])).toEqual({ min: 0, max: 0 });
  });

  it("paints the minimum of an own scale as the low end and the maximum as the high end", () => {
    const px = heatPixels([[0.005, 0.017]], 0.017, STOPS, 1, 1, 0.005);
    expect(px[0]).toBe(0);
    expect(px[4]).toBe(255);
  });

  it("writes the real ends in the legend", () => {
    expect(scaleEnds(0.017, 0.0049)).toEqual(["0.0049", "0.017"]);
    expect(scaleEnds(0.079, 1e-5)).toEqual(["0", "0.079"]);        // 1000 times smaller: indistinguishable from 0
    expect(scaleEnds(0.0001, 0.00001)).toEqual(["0.000010", "0.00010"]);
    expect(scaleEnds(0.017, 0.0021)).toEqual(["0.0021", "0.017"]);
    expect(scaleEnds(160)).toEqual(["0", "160"]);
  });

  it("starts attention and rollout on their own scale, the token maps on a common one", () => {
    expect(defaultScale("attn")).toBe("own");
    expect(defaultScale("rollout")).toBe("own");
    expect(defaultScale("token_norm")).toBe("common");
    expect(defaultScale("token_change")).toBe("common");
    expect(defaultScale("token_norm", [5, 12, null, 20])).toBe("common");
    expect(defaultScale("token_norm", [5, 20, 110])).toBe("own");
  });

  it("offers the choice except for the rollout and the map of one patch", () => {
    expect(hasScaleChoice("attn", false)).toBe(true);
    expect(hasScaleChoice("token_norm", false)).toBe(true);
    expect(hasScaleChoice("rollout", false)).toBe(false);
    expect(hasScaleChoice("attn", true)).toBe(false);
    expect(isScaleMode("own")).toBe(true);
    expect(isScaleMode("log")).toBe(false);
    expect(isScaleMode(null)).toBe(false);
  });
});

describe("the grid", () => {
  it("finds the peak cell", () => {
    expect(peakOf([[1, 2], [9, 3]])).toEqual({ row: 1, col: 0, value: 9 });
    expect(peakOf([])).toBeNull();
  });

  it("turns a click into a cell, inside the grid even at the edge", () => {
    expect(cellAt(0.5, 0.26, 4, 4)).toEqual({ row: 1, col: 2 });
    expect(cellAt(1, 1, 4, 4)).toEqual({ row: 3, col: 3 });
    expect(cellAt(0, 0, 4, 4)).toEqual({ row: 0, col: 0 });
  });

  it("converts a flat index to row and column and a cell to a box in percent", () => {
    expect(cellOf(10, 4)).toEqual({ row: 2, col: 2 });
    expect(cellBox(1, 3, 4, 4)).toEqual({ left: 75, top: 25, width: 25, height: 25 });
  });

  it("picks the stored query nearest to a click", () => {
    const queries = [5, 10, 15];       // (1,1), (2,2), (3,3) on a 4 x 4 grid
    expect(nearestQuery(queries, 4, 0, 0)).toBe(0);
    expect(nearestQuery(queries, 4, 2, 3)).toBe(1);
    expect(nearestQuery(queries, 4, 3, 3)).toBe(2);
    expect(nearestQuery(queries, 4, 1, 2)).toBe(0);       // tie between 5 and 10: the first
    expect(nearestQuery([], 4, 1, 1)).toBeNull();
  });
});

describe("a grid that is not square", () => {
  // 4 rows by 6 columns: a mix-up of height and width gives other cells here, not the same ones.
  it("reads a click as row from the height and column from the width", () => {
    expect(cellAt(0.9, 0.3, 4, 6)).toEqual({ row: 1, col: 5 });
    expect(cellAt(0.3, 0.9, 4, 6)).toEqual({ row: 3, col: 1 });
  });

  it("splits a flat index by the width, not the height", () => {
    expect(cellOf(16, 6)).toEqual({ row: 2, col: 4 });
    expect(cellBox(2, 4, 4, 6).left).toBeCloseTo((100 * 4) / 6);
    expect(cellBox(2, 4, 4, 6).top).toBeCloseTo(50);
    expect(cellBox(2, 4, 4, 6).width).toBeCloseTo(100 / 6);
    expect(cellBox(2, 4, 4, 6).height).toBeCloseTo(25);
  });

  it("finds the nearest stored query on a 4 x 6 grid", () => {
    const queries = [7, 10, 13, 16];       // (1,1), (1,4), (2,1), (2,4)
    expect(nearestQuery(queries, 6, 1, 5)).toBe(1);
    expect(nearestQuery(queries, 6, 3, 0)).toBe(2);
    expect(nearestQuery(queries, 6, 3, 5)).toBe(3);
  });

  it("draws the map row by row at the width of the grid", () => {
    const map = [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]];
    const px = heatPixels(map, 1, STOPS, 1, 1);
    expect(px).toHaveLength(4 * 6 * 4);
    expect(Array.from(px.slice((1 * 6 + 5) * 4, (1 * 6 + 5) * 4 + 3))).toEqual([255, 255, 255]);
    expect(peakOf(map)).toEqual({ row: 1, col: 5, value: 1 });
  });
});

describe("parameters", () => {
  it("clamps integers and falls back when it is not a number", () => {
    expect(clampInt("5", 1, 3, 2)).toBe(3);
    expect(clampInt("0", 1, 3, 2)).toBe(1);
    expect(clampInt("2.9", 1, 3, 1)).toBe(2);
    expect(clampInt("x", 1, 3, 2)).toBe(2);
    expect(clampInt(null, 1, 3, 2)).toBe(2);
    expect(clampInt("", 1, 3, 2)).toBe(2);
  });

  it("validates the layer and offers attention only when there is some", () => {
    expect(isLayer("rollout")).toBe(true);
    expect(isLayer("other")).toBe(false);
    expect(isLayer(null)).toBe(false);
    expect(layersAvailable(false)).toEqual(["token_norm", "token_change"]);
    expect(layersAvailable(true)).toEqual(["token_norm", "token_change", "attn", "rollout"]);
  });

  it("picks the epoch asked, else the best, else the last", () => {
    expect(pickEpoch([1, 3], 3, 1)).toBe(3);
    expect(pickEpoch([1, 3], 2, 1)).toBe(1);
    expect(pickEpoch([2, 4], 3, 1)).toBe(4);
    expect(pickEpoch([], 1, 1)).toBeNull();
  });

  it("plays block by block and stops at the last one", () => {
    expect(nextBlock(0, 3)).toBe(1);
    expect(nextBlock(2, 3)).toBeNull();
  });
});

describe("modules", () => {
  const step = xrayStep();

  it("groups by block in order of execution, the stem first and the head last", () => {
    const groups = groupByBlock(step.modules);
    expect(groups.map((g) => g.block)).toEqual([-1, 0, 1, 2]);
    expect(groups[1]!.modules.map((m) => m.index)).toEqual([1, 2]);
    expect(groups[1]!.fwdMs).toBeCloseTo(1.75);
    expect(groups[0]!.modules.map((m) => m.module.name)).toEqual(["backbone.patch_embed.proj", "head"]);
  });

  it("orders by time, slowest first, keeping depth order on ties and putting missing times last", () => {
    expect(byTime(step.modules)).toEqual([3, 1, 4, 0, 2, 5]);
    const flat = [{ ...step.modules[0]!, fwd_ms: 1 }, { ...step.modules[1]!, fwd_ms: null }, { ...step.modules[2]!, fwd_ms: 1 }];
    expect(byTime(flat)).toEqual([0, 2, 1]);
  });

  it("finds the longest times and sizes the bars", () => {
    expect(maxForward(step.modules)).toBe(3);
    expect(barWidth(3, 6)).toBe(50);
    expect(barWidth(0.001, 6)).toBe(2);
    expect(barWidth(null, 6)).toBe(0);
    expect(barWidth(7, 6)).toBe(100);
  });

  it("gives the share of the step that no module explains", () => {
    expect(outsideShare(step)).toBeCloseTo(31.33, 1);
    expect(outsideShare({ step_ms: null, outside_ms: 1 })).toBeNull();
  });

  it("shortens the name inside a block only", () => {
    expect(shortName("blocks.3.attn.qkv", 3)).toBe("attn.qkv");
    expect(shortName("layers.1.blocks.0.mlp.fc1", 2)).toBe("mlp.fc1");
    expect(shortName("layer2.1.conv1", 3)).toBe("conv1");
    expect(shortName("head", -1)).toBe("head");
  });
});

describe("histograms", () => {
  it("scales the bars to the tallest bin", () => {
    expect(histBars([1, 4, 2])).toEqual([0.25, 1, 0.5]);
    expect(histBars([0, 0])).toEqual([0, 0]);
  });

  it("draws a closed path with one step per bin", () => {
    const d = histPath([1, 2], 10, 20);
    expect(d.startsWith("M0 20 L")).toBe(true);
    expect(d.endsWith("L10 20 Z")).toBe(true);
    expect(d).toContain("5 0");
    expect(histPath([], 10, 20)).toBe("");
  });

  it("gives the bin edges between the minimum and the maximum", () => {
    expect(binEdges(-1, 1, 4)).toEqual([-1, -0.5, 0, 0.5, 1]);
  });
});

describe("text", () => {
  it("writes numbers as plain decimals with two significant digits", () => {
    expect(fmtPlain(0.00001)).toBe("0.000010");
    expect(fmtPlain(0.0021)).toBe("0.0021");
    expect(fmtPlain(0.0789)).toBe("0.079");
    expect(fmtPlain(4)).toBe("4");
    expect(fmtPlain(0.4)).toBe("0.4");
    expect(fmtPlain(1234)).toBe("1200");
    expect(fmtPlain(0)).toBe("0");
  });

  it("tells a tiny share from zero", () => {
    expect(isTinyShare(0.0009)).toBe(true);
    expect(isTinyShare(0.001)).toBe(false);
    expect(isTinyShare(0)).toBe(false);
    expect(isTinyShare(null)).toBe(false);
  });

  it("writes a small share of the attention with a decimal instead of rounding it to zero", () => {
    expect(fmtSmallShare(0.0009)).toBe("<0.1%");
    expect(fmtSmallShare(0.0042)).toBe("0.4%");
    expect(fmtSmallShare(0.1)).toBe("10%");
    expect(fmtSmallShare(0)).toBe("0%");
    expect(fmtSmallShare(null)).toBe("-");
  });

  it("writes times with three significant digits", () => {
    expect(fmtMs(0.12345)).toBe("0.123 ms");
    expect(fmtMs(12.34)).toBe("12.3 ms");
    expect(fmtMs(250.4)).toBe("250 ms");
    expect(fmtMs(null)).toBe("-");
  });

  it("writes statistics and shares", () => {
    expect(fmtStat(0.001234)).toBe("1.23e-3");
    expect(fmtStat(null)).toBe("-");
    expect(fmtShare(0.154)).toBe("15%");
    expect(fmtShare(undefined)).toBe("-");
  });
});

describe("the strip and the step", () => {
  const step = xrayStep({ overhead_ms: 4.4, outside_ms: 5 });

  it("writes the mean of a token map and the peak of an attention map", () => {
    const map = [[0.1, null], [0.5, 0.3]];
    expect(frameStat("token_norm", map)).toBeCloseTo(0.3);
    expect(frameStat("attn", map)).toBe(0.5);
    expect(meanOf([[null]])).toBeNull();
  });

  it("cuts the step into pieces that add up to it, with the backward from the last block", () => {
    const parts = stepParts(step);
    expect(parts.reduce((s, p) => s + p.ms, 0)).toBeCloseTo(0.625 + 8 + 12 + 5 + 4.4);
    expect(parts.filter((p) => p.kind === "bwd").map((p) => p.block)).toEqual([2, 1, 0]);
    expect(partTotals(parts)).toEqual([
      { kind: "fwdOut", ms: 0.625 }, { kind: "fwd", ms: 8 }, { kind: "bwd", ms: 12 }, { kind: "rest", ms: 5 }, { kind: "overhead", ms: 4.4 },
    ]);
    // Without its own time, the cost of measuring is inside the rest and the name says it.
    expect(stepParts({ ...step, overhead_ms: null }).at(-1)).toEqual({ kind: "restAll", block: null, ms: 5 });
  });

  it("puts each module in its block and leaves empty what a block does not have", () => {
    const rows = moduleMatrix(step.modules, 3);
    expect(rows.map((r) => [r.name, r.cells])).toEqual([["attn.qkv", [1, 3, 4]], ["mlp.act", [2, null, null]]]);
  });

  it("uses decades only when the values span more than two, and never when told not to", () => {
    expect(matrixScale([0.5, 1, null])).toEqual({ min: 0, max: 1, log: false });
    expect(matrixScale([0.001, 1])).toEqual({ min: 0.001, max: 1, log: true });
    expect(matrixScale([0.001, 1], false).log).toBe(false);
    expect(matrixScale([null, 0])).toEqual({ min: 0, max: 0, log: false });
    expect(matrixUnit(0.1, { min: 0.01, max: 1, log: true })).toBeCloseTo(0.5);
    expect(matrixUnit(0, { min: 0.01, max: 1, log: true })).toBe(0);
  });

  it("does not let one slow module leave the others without shade", () => {
    const times = [...Array.from({ length: 39 }, () => 0.5), 5];
    const s = matrixScale(times, false);
    expect(s).toEqual({ min: 0, max: 0.5, log: false, capped: true });
    expect(matrixUnit(5, s)).toBe(1);
  });
});
