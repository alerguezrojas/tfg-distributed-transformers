import { describe, expect, it } from "vitest";
import { turnTo, turned } from "./turn";

const near = (a: Float32Array, b: Float32Array): number => Math.max(...a.map((v, i) => Math.abs(v - b[i]!)));

/** Points in no special arrangement, the same ones every time. */
const points = (n: number, dims: number): Float32Array => Float32Array.from({ length: n * dims }, (_, i) => Math.sin(7.3 * i * i + 1) * (1 + (i % dims)));

const MIRROR = Float64Array.from([-1, 0, 0, 0, 1, 0, 0, 0, 1]);
const SPIN = Float64Array.from([0, 1, 0, 0, 0, 1, 1, 0, 0]);         // the axes change places

describe("turning a map to the one that was on screen", () => {
  it.each([["mirror", MIRROR], ["change of axes", SPIN]])("undoes a %s", (_, t) => {
    const before = points(40, 3);
    const after = turned(before, t, 3);
    expect(near(before, after)).toBeGreaterThan(1);
    expect(near(turned(after, turnTo(after, before, 3), 3), before)).toBeLessThan(1e-5);
  });

  it("works on the plane, and with points that also moved", () => {
    const before = points(60, 2);
    const a = 2.4;
    const moved = turned(before, Float64Array.from([Math.cos(a), Math.sin(a), -Math.sin(a), Math.cos(a)]), 2).map((v, i) => v + 0.05 * Math.sin(i));
    expect(near(turned(moved, turnTo(moved, before, 2), 2), before)).toBeLessThan(0.12);
  });

  it("settles a map that is flat along one axis", () => {
    const before = points(20, 3).map((v, i) => (i % 3 === 2 ? 0 : v));
    const after = turned(before, MIRROR, 3);
    expect(near(turned(after, turnTo(after, before, 3), 3), before)).toBeLessThan(1e-4);
  });

  it("never stretches", () => {
    const q = turnTo(points(30, 3), points(30, 3).map((v, i) => 5 * v + Math.cos(i)), 3)!;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
      expect(q[3 * a]! * q[3 * b]! + q[3 * a + 1]! * q[3 * b + 1]! + q[3 * a + 2]! * q[3 * b + 2]!).toBeCloseTo(a === b ? 1 : 0, 6);
    }
  });

  it("leaves the points alone when they say nothing", () => {
    const flat = new Float32Array(12);
    expect(turnTo(flat, points(4, 3), 3)).toBeNull();
    expect(turnTo(points(4, 3), points(5, 3), 3)).toBeNull();
    expect([...turned(points(2, 3), null, 3)]).toEqual([...points(2, 3)]);
  });
});
