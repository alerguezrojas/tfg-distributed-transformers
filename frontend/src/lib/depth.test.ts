import { describe, expect, it } from "vitest";
import { depthView } from "../test/depthFixtures";
import { byClass, depthRows, imagesAt, perBlock } from "./depth";

describe("in which block each answer is settled", () => {
  const e = { block: [1, 3, 3, 3], correct: [true, true, false, true] };

  it("counts the images of each block and lists the wrong ones first", () => {
    expect(perBlock(e, 4)).toEqual([1, 0, 3, 0]);
    expect(imagesAt(e, 3)).toEqual([2, 1, 3]);
    expect(imagesAt(e, 2)).toEqual([]);
  });

  it("gives the block with half of each class, and nothing about a class with few images", () => {
    const v = { groups: ["a", "b", "c"], group: [...Array(5).fill(0), ...Array(6).fill(1), 2] };
    expect(byClass(v, { block: [1, 1, 2, 4, 4, 3, 3, 3, 4, 4, 4, 1] })).toEqual([
      { group: 1, count: 6, half: 3 },
      { group: 0, count: 5, half: 2 },
    ]);
  });

  it("has the same figures in the table", () => {
    const v = depthView();
    expect(depthRows(v, v.epochs![1]!)).toEqual({
      header: ["Block", "Already settled", "Right answers", "Neighbours of its class", "Neighbours at random"],
      rows: [["1", "0 %", "25 %", "30 %", "33 %"], ["2", "50 %", "50 %", "50 %", "33 %"], ["3", "100 %", "75 %", "80 %", "33 %"]],
    });
  });
});
