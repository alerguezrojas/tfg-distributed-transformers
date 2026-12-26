import { describe, expect, it } from "vitest";
import { datasetMap } from "../../test/cloudFixtures";
import { ALL, mapLegend, nearOf, NONE, paintMap, readMap, SOME } from "./dataset";

const d = readMap(datasetMap());
const counts = (rows: { key: number; count: number }[]) => rows.map((r) => [r.key, r.count]);

describe("a dataset before training", () => {
  it("reads each image with its neighbours of train", () => {
    expect(d.n).toBe(6);
    expect(nearOf(d, 4)).toEqual([2, 0]);
    expect(d.frames[0]!.correct).toEqual([true, true, false, false, true, false]);      // what most of its neighbours are of
  });

  it("counts by class, by split and by how many neighbours are alike", () => {
    expect(counts(mapLegend(d, "class"))).toEqual([[0, 2], [1, 2], [2, 2]]);
    expect(counts(mapLegend(d, "split"))).toEqual([[0, 4], [1, 1], [2, 1]]);
    expect(counts(mapLegend(d, "near"))).toEqual([[NONE, 3], [SOME, 3], [ALL, 0]]);
  });

  it("paints what the legend says and lights the row chosen", () => {
    for (const by of ["class", "split", "near"] as const)
      for (const row of mapLegend(d, by)) {
        const { colours, lit } = paintMap(d, by, row.key);
        expect(lit.reduce((a, b) => a + b, 0)).toBe(row.count);
        const i = lit.indexOf(1);
        if (i >= 0) expect([...colours.subarray(i * 3, i * 3 + 3)].map((v) => Math.round(v * 255).toString(16).padStart(2, "0")).join("")).toBe(row.colour.slice(1));
      }
    expect([...paintMap(d, "near", null).lit]).toEqual([1, 1, 1, 1, 1, 1]);
  });

  it("with several labels per image, by the class chosen", () => {
    const multi = readMap(datasetMap({ task: "multilabel", labels: [[0, 1], [0], [], [2], [1], [1]], guess: [], copying: null, largest: null }));
    expect(counts(mapLegend(multi, "class"))).toEqual([[1, 3], [0, 2], [2, 1]]);
    expect([...paintMap(multi, "class", 1).lit]).toEqual([1, 0, 0, 0, 1, 1]);
  });
});
