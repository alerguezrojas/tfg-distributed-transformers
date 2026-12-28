import { describe, expect, it } from "vitest";
import { sheetsView } from "../../test/cloudFixtures";
import { lines, quietBlocks, readSheets } from "./data";

describe("the network block by block", () => {
  it("reads the places of the images after each block and how much it has changed", () => {
    const c = readSheets(sheetsView());
    expect(c.blocks).toEqual([1, 6]);
    expect([...c.frames[1]!.xy.slice(8, 12)]).toEqual([0, 0, 2, 0]);
    expect(c.frames[1]!.change!.map((v) => Number(v!.toFixed(2)))).toEqual([0.02, 0.4]);
  });

  it("does not make up a change when it is not known, nor a negative one", () => {
    const view = sheetsView();
    view.epochs[0]!.same = null;
    view.epochs[1]!.same = [null, 1.0001];
    const c = readSheets(view);
    expect(c.frames[0]!.change).toBeNull();
    expect(c.frames[1]!.change).toEqual([null, 0]);
    expect(c.frames.map(quietBlocks)).toEqual([null, null]);
  });

  it("counts the first blocks that training left as they were", () => {
    const c = readSheets(sheetsView());
    expect(c.frames.map(quietBlocks)).toEqual([2, 1]);
    expect(quietBlocks({ ...c.frames[1]!, change: [0.1, 0] })).toBe(0);
  });

  it("follows the middle of a class only when it has several images", () => {
    const c = readSheets(sheetsView({ pos: [1, 2, 3, 4, 5], labels: [[0], [0], [0], [1], [1]] }));
    expect(lines(c, c.frames[0]!, "true", null).map((l) => l.of)).toEqual([[0, 1, 2]]);
    expect(lines(c, c.frames[0]!, "true", 1)).toEqual([]);
  });

  it("with several labels per image follows the chosen class alone", () => {
    const c = readSheets(sheetsView({ task: "multilabel", labels: [[0], [0, 1], [0, 1], [1]] }));
    expect(lines(c, c.frames[0]!, "true", null)).toEqual([]);
    expect(lines(c, c.frames[0]!, "true", 1).map((l) => l.of)).toEqual([[1, 2, 3]]);
  });
});
