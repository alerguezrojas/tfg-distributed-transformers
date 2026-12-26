import { describe, expect, it } from "vitest";
import { reliefView } from "../../test/cloudFixtures";
import { groupOf } from "../cloud3d/data";
import { groundOf, mistakes, raise, readRelief, spread } from "./data";

/** Height of the ground at the cell nearest to a place, with images at ``at``. */
function heightAt(at: number[], heights: number[], x: number, y: number, side = 41): number {
  const g = groundOf(Float32Array.from(at), side, 0.1);
  const cell = (v: number) => Math.round(((v + 1) / 2) * (side - 1));
  return raise(g, heights, new Float32Array(side * side))[cell(y) * side + cell(x)]!;
}

describe("the relief of errors", () => {
  it("reads the map once and the heights of each epoch", () => {
    const c = readRelief(reliefView());
    expect([...c.floor.slice(6)]).toEqual([-2, 1]);
    expect([...c.frames[1]!.height].map((v) => Number(v.toFixed(2)))).toEqual([0.1, 0.75, 0.2, 0.5]);
  });

  it("raises the ground where several images fail together and hardly for one alone", () => {
    const together = [0.5, 0.5, 0.52, 0.5, 0.5, 0.52, 0.48, 0.5, 0.5, 0.48, 0.52, 0.52, 0.48, 0.48, 0.52, 0.48, 0.48, 0.52];
    const many = heightAt(together, Array(9).fill(1), 0.5, 0.5);
    const one = heightAt([0.5, 0.5], [1], 0.5, 0.5);
    expect(many).toBeGreaterThan(0.85);
    expect(one).toBeCloseTo(0.5, 5);                       // half way: as much as the level ground
    expect(heightAt([...together, 0.5, 0.5], [...Array(9).fill(0), 1], 0.5, 0.5)).toBeLessThan(0.12);
  });

  it("has no ground where there are no images", () => {
    const g = groundOf(Float32Array.from([-0.9, -0.9]), 21, 0.075);
    expect(g.solid[0]).toBeGreaterThan(0.1);
    expect(g.solid[20 * 21 + 20]).toBeLessThan(1e-6);
  });

  it("fits nearly all the images in the map and leaves the far ones on its edge", () => {
    const floor = Float32Array.from([...Array.from({ length: 298 }, (_, i) => (i % 2 ? 2 : -1)), 50, -50]);
    const at = spread(floor);
    expect([at[0], at[1], at[298], at[299]]).toEqual([-0.5, 1, 1, -1]);
    expect([...spread(new Float32Array(4))]).toEqual([0, 0, 0, 0]);
  });

  it("counts what is taken for what in the difficult zones", () => {
    const c = readRelief(reliefView());
    const group = (i: number) => groupOf(c, i);
    expect(mistakes(c, c.frames[0]!, group)).toEqual([{ group: 0, answer: 2, count: 2 }, { group: 1, answer: 2, count: 1 }, { group: 2, answer: 0, count: 1 }]);
    expect(mistakes(c, c.frames[1]!, group)).toEqual([{ group: 0, answer: 1, count: 1 }]);
    expect(mistakes({ single: false }, c.frames[0]!, group)).toEqual([]);
  });
});
