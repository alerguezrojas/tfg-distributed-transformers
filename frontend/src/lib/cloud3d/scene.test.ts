import { Scene, type LineSegments } from "three";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Dots } from "./dots";
import { CloudScene } from "./scene";

const stage = vi.hoisted(() => ({ go: vi.fn(), fit: vi.fn(() => ({})), draw: vi.fn(), clear: vi.fn(), still: true }));
vi.mock("../net3d/stage", () => ({ Stage: vi.fn(function () { return Object.assign(stage, { scene: new Scene(), size: { x: 1, y: 1 } }); }) }));

const apart = (a: ArrayLike<number>, b: ArrayLike<number>): number => Math.max(...Array.from(a, (v, i) => Math.abs(v - b[i]!)));
const cloud = (...shift: number[]) => shift.map((s) => Float32Array.from({ length: 12 }, (_, i) => i + s));

describe("the camera of the cloud", () => {
  beforeEach(() => vi.clearAllMocks());

  it("stays where the user left it when an epoch arrives", () => {
    const s = new CloudScene(document.createElement("div"), "cloud");
    s.setFrames(cloud(0, 1));
    s.setGuest(null);
    s.setEpoch(1);
    expect(stage.go).toHaveBeenCalledTimes(1);
    s.setFrames(cloud(0, 1, 2));
    s.setEpoch(2);
    expect(stage.go).toHaveBeenCalledTimes(1);
  });

  it("does not see the cloud turn when an epoch changes its axes", () => {
    const drawn = vi.spyOn(Dots.prototype, "move");
    const points = Float32Array.from({ length: 30 }, (_, i) => Math.sin(7.3 * i * i + 1));
    const other = points.map((v, i) => (i % 3 === 0 ? -v : v));                // the same images, mirrored
    const s = new CloudScene(document.createElement("div"), "cloud");
    s.setFrames([points]);
    s.setEpoch(0);
    const before = drawn.mock.lastCall![0];
    s.setFrames([other, other]);
    s.setEpoch(1);
    expect(apart(drawn.mock.lastCall![0], before)).toBeLessThan(0.05);
    s.setGuest({ frame: 1, xyz: [...other.subarray(0, 3)], near: [1] });       // told on the new axes: over its twin
    expect(apart(drawn.mock.lastCall![0], before)).toBeLessThan(0.05);
  });

  it("makes room for an image of the user once, and again when it is taken out", () => {
    const s = new CloudScene(document.createElement("div"), "cloud");
    s.setFrames(cloud(0, 1));
    const guest = { frame: 1, xyz: [30, 0, 0], near: [0, 2] };
    s.setGuest(guest);
    expect(stage.go).toHaveBeenCalledTimes(2);
    s.setGuest({ ...guest, near: [0, 2] });
    s.setFrames(cloud(0, 1, 2));
    expect(stage.go).toHaveBeenCalledTimes(2);
    s.setGuest(null);
    expect(stage.go).toHaveBeenCalledTimes(3);
  });

  it("ties the selected image to its neighbours without moving the camera", () => {
    const s = new CloudScene(document.createElement("div"), "cloud");
    s.setFrames(cloud(0));
    s.setEpoch(0);
    const went = stage.go.mock.calls.length;
    s.setSelected(1);
    s.setNear([0, 3]);
    const lines = () => (stage as unknown as { scene: Scene }).scene.children.filter((o) => o.type === "LineSegments").at(-1) as LineSegments;
    const ends = () => [...lines().geometry.getAttribute("position").array];
    const at = (i: number) => [0, 1, 2].map((k) => (i * 3 + k) * 1.25);
    expect(lines().visible).toBe(true);
    expect(ends().map((v) => +v.toFixed(3))).toEqual([...at(1), ...at(0), ...at(1), ...at(3)].map((v) => +v.toFixed(3)));
    s.setNear([]);
    expect(lines().visible).toBe(false);
    expect(stage.go).toHaveBeenCalledTimes(went);
  });
});
