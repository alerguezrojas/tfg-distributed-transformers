import { describe, expect, it } from "vitest";
import { cloudView } from "../../test/cloudFixtures";
import { chosenRow, groupOf, legend, outside, paint, reach, readCloud, strangers } from "./data";

describe("the cloud of images", () => {
  it("reads the positions of every epoch and the true class of each image", () => {
    const c = readCloud(cloudView({ labels: [[0], [], [1], [0, 2]] }));
    expect([...c.frames[1]!.xyz.slice(9)]).toEqual([0, 0, -4]);
    expect([0, 1, 2, 3].map((i) => groupOf(c, i))).toEqual([0, 4, 1, 3]);
    expect(reach(c.frames)).toBe(4);
  });

  it("counts the images of each colour", () => {
    const c = readCloud(cloudView());
    const counts = (by: "true" | "pred" | "outcome", k = 1) => legend(c, c.frames[k]!, by).map((r) => [r.key, r.count]);
    expect(counts("true")).toEqual([[0, 2], [1, 1], [2, 1]]);
    expect(counts("pred", 0)).toEqual([[0, 1], [1, 3]]);
    expect(counts("outcome")).toEqual([[1, 3], [0, 1]]);
  });

  it("keeps the row of a class that is predicted only at other epochs, and ignores one that does not exist", () => {
    const v = cloudView();
    v.epochs![1]!.pred = [0, 0, 2, 2];
    const c = readCloud(v);
    const rows = legend(c, c.frames[0]!, "pred");
    expect(rows.map((r) => [r.key, r.count])).toEqual([[0, 1], [1, 3], [2, 0]]);
    expect([chosenRow(rows, "2"), chosenRow(rows, "99"), chosenRow(rows, "abc"), chosenRow(rows, ""), chosenRow(rows, null)]).toEqual([2, null, null, null, null]);
  });

  it("with several labels per image counts each one, the most common first", () => {
    const c = readCloud(cloudView({ task: "multilabel", labels: [[1], [0, 1], [], [1, 2]] }));
    expect(legend(c, c.frames[0]!, "true").map((r) => [r.key, r.count])).toEqual([[1, 3], [0, 1], [2, 1]]);
    expect([...paint(c, c.frames[0]!, "true", 0).lit]).toEqual([0, 1, 0, 0]);
    expect(strangers(c, 0, 8)).toEqual([]);
  });

  it("paints with the colours of the legend and lights the chosen row", () => {
    const c = readCloud(cloudView());
    const { colours, lit } = paint(c, c.frames[0]!, "true", 1);
    expect([...lit]).toEqual([0, 0, 1, 0]);
    expect([...colours.slice(0, 3)]).toEqual([...colours.slice(3, 6)]);
    expect([...colours.slice(0, 3)]).not.toEqual([...colours.slice(6, 9)]);
    expect([...paint(c, c.frames[0]!, "outcome", 0).lit]).toEqual([0, 1, 0, 1]);
  });

  it("gives the degrees of a scale the steps of a ramp", () => {
    const c = readCloud(cloudView({ ordered: true }));
    expect(legend(c, c.frames[0]!, "true").map((r) => r.colour)).toEqual(["#7d6cf0", "#2fb8a0", "#fde047"]);
  });

  it("lists the images among those of other classes, the most constant ones first", () => {
    const c = readCloud(cloudView());
    expect(strangers(c, 1, 8)).toEqual([0, 1, 3]);         // the three with the same mean, by position
    expect(strangers(c, 0, 1)).toEqual([0]);
  });

  it("gives the view the points of any epoch near the edge, but not the few that are far away", () => {
    const frames = [new Float32Array([1, 1, 1, 0, -9.5, 0]), new Float32Array([9, 0, 0, 0, 0, 40])];
    expect(outside(frames, 8.6, 10)).toEqual([[0, -9.5, 0], [9, 0, 0]]);
  });
});
