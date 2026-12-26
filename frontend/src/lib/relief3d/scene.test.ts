import { Scene } from "three";
import { expect, it, vi } from "vitest";
import { Dots } from "../cloud3d/dots";
import type { Relief } from "./data";
import { ReliefScene } from "./scene";

const stage = vi.hoisted(() => ({ go: vi.fn(), fit: vi.fn(() => ({})), draw: vi.fn(), clear: vi.fn(), label: vi.fn(), still: true }));
vi.mock("../net3d/stage", () => ({ Stage: vi.fn(function () { return Object.assign(stage, { scene: new Scene(), size: { x: 1, y: 1 }, host: { clientWidth: 800, clientHeight: 600 } }); }) }));

it("another map of the same images stays as close as it can to the one on screen, with the camera where it was", () => {
  const drawn = vi.spyOn(Dots.prototype, "move");
  const floor = Float32Array.from({ length: 24 }, (_, i) => Math.sin(7.3 * i * i + 1));
  const relief = (f: Float32Array) => ({ n: 12, floor: f, frames: [{ height: new Float32Array(12).fill(0.3) }] }) as unknown as Relief;
  const s = new ReliefScene(document.createElement("div"), "relief");
  s.setData(relief(floor));
  s.setEpoch(0);
  const before = Array.from(drawn.mock.lastCall![0]);
  const seen = stage.go.mock.calls.length;
  s.setData(relief(floor.map((_, i) => (i % 2 ? floor[i - 1]! : -floor[i + 1]!))));             // a quarter turn
  s.setEpoch(0);
  const after = Array.from(drawn.mock.lastCall![0]);
  expect(Math.max(...after.map((v, i) => Math.abs(v - before[i]!)))).toBeLessThan(1e-4);
  expect(stage.go).toHaveBeenCalledTimes(seen);
});
