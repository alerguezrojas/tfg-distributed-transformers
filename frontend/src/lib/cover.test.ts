import { describe, expect, it } from "vitest";
import { onScreen, PICTURES, places, placeAt, ringFor, type Screen } from "./cover";

// Screen and the box of the name on it (Georgia is about 5.3 em wide for "ParaViT-Lab").
const screenOf = (width: number, height: number): Screen => {
  const em = width < 640 ? width * 0.125 : Math.min(width * 0.1, height * 0.24, 272);
  return { width, height, middle: height * 0.44, halfW: em * 2.65, halfH: em / 2 };
};
const SCREENS = [[1440, 900], [2560, 1440], [1920, 1080], [1024, 768], [1024, 600], [390, 844], [320, 568], [844, 480]] as const;

describe("the ring of the cover", () => {
  it.each(SCREENS)("never has a picture over the name at %i x %i", (w, h) => {
    const s = screenOf(w, h);
    const r = ringFor(s);
    for (let k = 0; k < 500; k++) {
      const p = placeAt(r, k / 500);
      if (p.z < 0) continue; // behind it they may pass
      const q = onScreen(r, p);
      expect(Math.abs(q.x) - q.half > s.halfW - 1 || Math.abs(q.y) - q.half > s.halfH - 1, `at ${k / 500} of a turn`).toBe(true);
    }
  });

  it.each(SCREENS)("stays above the foot of the screen, with room between pictures, at %i x %i", (w, h) => {
    const s = screenOf(w, h);
    const r = ringFor(s);
    const q = onScreen(r, placeAt(r, 0.25));
    expect(q.y + q.half).toBeLessThan(h - s.middle - 40);
    const [a, b] = places(r, 0);
    expect(Math.hypot(a!.x - b!.x, a!.y - b!.y, a!.z - b!.z)).toBeGreaterThan(r.size * 1.24);
  });

  it("brings them near in patches and takes them away whole", () => {
    const r = ringFor(screenOf(1440, 900));
    expect(r.n).toBeGreaterThanOrEqual(12);
    expect(r.n).toBeLessThanOrEqual(PICTURES);
    const front = placeAt(r, 0.25);
    const back = placeAt(r, 0.75);
    expect([front.open, back.open]).toEqual([1, 0]);
    expect(front.z).toBeGreaterThan(0);
    expect(back.z).toBeLessThan(0);
    expect(onScreen(r, front).half).toBeGreaterThan(1.8 * onScreen(r, back).half);
  });
});
