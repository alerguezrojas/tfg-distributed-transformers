import { Scene } from "three";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { CloudScene } from "./scene";

const stage = vi.hoisted(() => ({ go: vi.fn(), fit: vi.fn(() => ({})), draw: vi.fn(), clear: vi.fn(), still: true }));
vi.mock("../net3d/stage", () => ({ Stage: vi.fn(function () { return Object.assign(stage, { scene: new Scene(), size: { x: 1, y: 1 } }); }) }));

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
});
