import { describe, expect, it } from "vitest";
import type { DynamicsSample, EmbeddingPoint } from "./api";
import { DARK, LIGHT } from "./charts";
import {
  REGIONS,
  camCaption,
  cartographyOption,
  cartographyRows,
  categoryStyle,
  embeddingGroups,
  embeddingOption,
  embeddingRows,
  flipsOption,
  flipsRows,
  regionColour,
  regionSamples,
  stripNote,
} from "./monitorCharts";

const point = (pos: number, t: string, p: string, correct: boolean, x = pos, y = -pos): EmbeddingPoint => ({
  pos,
  x,
  y,
  true: t,
  pred: p,
  true_group: t,
  pred_group: p,
  correct,
});

const POINTS = [point(0, "b", "b", true), point(1, "a", "b", false), point(2, "multiple", "a", false), point(3, "a", "a", true)];
const VIEW = { points: POINTS, classes: ["a", "b"] };

describe("embeddingGroups", () => {
  it("follows the order of the classes, with the multi-label groups last", () => {
    expect(embeddingGroups(VIEW, "true", LIGHT).map((g) => g.key)).toEqual(["a", "b", "multiple"]);
    expect(embeddingGroups(VIEW, "pred", LIGHT).map((g) => g.key)).toEqual(["a", "b"]);
  });

  it("gives a class the same colour whether it is the true or the predicted one", () => {
    const colour = (by: "true" | "pred", key: string) => embeddingGroups(VIEW, by, LIGHT).find((g) => g.key === key)?.color;
    expect(colour("true", "b")).toBe(colour("pred", "b"));
    expect(colour("true", "a")).toBe(LIGHT.series[0]);
  });

  it("splits by outcome and drops an empty group", () => {
    const g = embeddingGroups(VIEW, "outcome", LIGHT);
    expect(g.map((x) => [x.key, x.points.length])).toEqual([["right", 2], ["wrong", 2]]);
    expect(embeddingGroups({ ...VIEW, points: [POINTS[0]!] }, "outcome", LIGHT).map((x) => x.key)).toEqual(["right"]);
  });

  it("keeps every point in exactly one group", () => {
    for (const by of ["true", "pred", "outcome"] as const) {
      expect(embeddingGroups(VIEW, by, DARK).reduce((n, g) => n + g.points.length, 0)).toBe(POINTS.length);
    }
  });
});

describe("categoryStyle", () => {
  it("changes the symbol once the six colours are used", () => {
    expect(categoryStyle(0, LIGHT)).toEqual({ color: LIGHT.series[0], symbol: "circle" });
    expect(categoryStyle(6, LIGHT)).toEqual({ color: LIGHT.series[0], symbol: "rect" });
  });
});

describe("embeddingOption and its table", () => {
  it("draws one scatter series per group, with the sample in the tooltip", () => {
    const o = embeddingOption(VIEW, "true", LIGHT) as { series: { type: string; name: string; data: { value: number[]; tip: string }[] }[] };
    expect(o.series.map((s) => [s.type, s.name])).toEqual([["scatter", "a"], ["scatter", "b"], ["scatter", "Several classes"]]);
    expect(o.series[0]?.data.map((d) => d.value)).toEqual([[1, -1], [3, -3]]);
    expect(o.series[0]?.data[0]?.tip).toContain("#1");
    expect(o.series[0]?.data[0]?.tip).toContain("predicted: b");
  });

  it("lists every point in the table", () => {
    const t = embeddingRows(VIEW);
    expect(t.header).toHaveLength(6);
    expect(t.rows).toHaveLength(4);
    expect(t.rows[1]).toEqual(["1", "1.0000", "-1.0000", "a", "b", "Wrong"]);
  });
});

const sample = (pos: number, region: string, confidence: number, variability = 0.1, correctness = 0.5): DynamicsSample => ({
  pos,
  true: "a",
  pred: "b",
  correct: false,
  confidence,
  variability,
  correctness,
  region,
});
const SAMPLES = [sample(0, "hard", 0.3), sample(1, "easy", 0.9), sample(2, "hard", 0.1), sample(3, "ambiguous", 0.5, 0.3), sample(4, "hard", 0.1)];

describe("regionSamples", () => {
  it("lists a region from the least confident, ties by position", () => {
    expect(regionSamples(SAMPLES, "hard").map((s) => s.pos)).toEqual([2, 4, 0]);
    expect(regionSamples(SAMPLES, "easy").map((s) => s.pos)).toEqual([1]);
  });

  it("does not reorder the samples it was given", () => {
    const copy = SAMPLES.map((s) => s.pos);
    regionSamples(SAMPLES, "hard");
    expect(SAMPLES.map((s) => s.pos)).toEqual(copy);
  });
});

describe("cartographyOption", () => {
  it("draws a series per region with variability on x and confidence on y", () => {
    const o = cartographyOption({ samples: SAMPLES }, "region", LIGHT) as { series: { name: string; data: { value: number[] }[] }[] };
    expect(o.series.map((s) => s.name)).toEqual(["Hard", "Ambiguous", "Easy"]);
    expect(o.series.map((s) => s.data.length)).toEqual([3, 1, 1]);
    expect(o.series[1]?.data[0]?.value).toEqual([0.3, 0.5]);
  });

  it("colours by the share of epochs right with a continuous scale from 0 to 1", () => {
    const o = cartographyOption({ samples: SAMPLES }, "correct", DARK) as {
      series: { data: { value: number[] }[] }[];
      visualMap: { min: number; max: number; dimension: number };
    };
    expect(o.series).toHaveLength(1);
    expect(o.series[0]?.data[0]?.value).toEqual([0.1, 0.3, 0.5]);
    expect([o.visualMap.min, o.visualMap.max, o.visualMap.dimension]).toEqual([0, 1, 2]);
  });

  it("uses a different colour for each region", () => {
    expect(new Set(REGIONS.map((r) => regionColour(r, LIGHT))).size).toBe(3);
  });

  it("has one table row per sample", () => {
    const t = cartographyRows({ samples: SAMPLES });
    expect(t.rows).toHaveLength(5);
    expect(t.rows[3]).toEqual(["3", "a", "b", "0.500", "0.300", "0.500", "Ambiguous"]);
  });
});

describe("flips", () => {
  const flips = [
    { epoch: 2, to_wrong: 3, to_right: 5 },
    { epoch: 3, to_wrong: 0, to_right: 1 },
  ];

  it("draws two bar series over the epochs", () => {
    const o = flipsOption({ flips }, LIGHT) as { xAxis: { data: string[] }; series: { type: string; name: string; data: number[] }[] };
    expect(o.xAxis.data).toEqual(["2", "3"]);
    expect(o.series.map((s) => [s.type, s.name, s.data])).toEqual([
      ["bar", "Right to wrong", [3, 0]],
      ["bar", "Wrong to right", [5, 1]],
    ]);
  });

  it("writes the same numbers in the table", () => {
    expect(flipsRows({ flips }).rows).toEqual([["2", "3", "5"], ["3", "0", "1"]]);
  });
});

describe("Grad-CAM strip", () => {
  const ev = { classes: ["ISUP 0", "ISUP 1"] };

  it("names the class each map explains", () => {
    expect(camCaption(ev, { epoch: 3, cam_class: 1 })).toBe("Epoch 3, explains ISUP 1");
  });

  it("says when the class was not stored, and falls back to the index of an unknown one", () => {
    expect(camCaption(ev, { epoch: 3, cam_class: null })).toBe("Epoch 3, class not stored");
    expect(camCaption(ev, { epoch: 3, cam_class: 7 })).toBe("Epoch 3, explains 7");
  });

  it("tells whether it shows all the epochs with maps or a selection", () => {
    expect(stripNote(8, 15)).toBe("Showing 8 of the 15 epochs that stored a map, evenly spaced.");
    expect(stripNote(5, 5)).toBe("Showing the 5 epochs that stored a map.");
  });
});
