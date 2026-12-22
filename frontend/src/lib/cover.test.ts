import { describe, expect, it } from "vitest";
import { PATCHES, PICTURES, places, track, type Place, type Scene } from "./cover";

// Screen and the box of the name on it (Georgia is about 5.6 em wide for "ParaViT-Lab").
const scene = (width: number, height: number): Scene => {
  const em = width < 640 ? width * 0.125 : Math.min(width * 0.1, height * 0.24, 272);
  return { width, height, halfW: em * 2.85, halfH: em / 2 };
};
const SCREENS = [[1440, 900], [2560, 1440], [1920, 1080], [1024, 768], [390, 844], [320, 568], [844, 480]] as const;

const halfOf = (p: Place) => (p.size * (1 + (p.gap * (PATCHES - 1)) / PATCHES)) / 2;

describe("the pictures of the cover", () => {
  it.each(SCREENS)("never touch the name at %i x %i", (w, h) => {
    const s = scene(w, h);
    const tr = track(s);
    for (let k = 0; k < 400; k++) {
      for (const p of places(tr, k / 400 / tr.n)) {
        const half = halfOf(p);
        const apart = Math.abs(p.x) - half > s.halfW || Math.abs(p.y) - half > s.halfH;
        expect(apart, `picture ${p.picture} at turn ${k}`).toBe(true);
      }
    }
  });

  it.each(SCREENS)("nor each other at %i x %i", (w, h) => {
    const tr = track(scene(w, h));
    for (let k = 0; k < 60; k++) {
      const all = places(tr, k / 60 / tr.n);
      for (const [i, p] of all.entries())
        for (const q of all.slice(i + 1)) {
          const reach = halfOf(p) + halfOf(q);
          expect(Math.abs(p.x - q.x) > reach || Math.abs(p.y - q.y) > reach, `${p.picture} and ${q.picture} at turn ${k}`).toBe(true);
        }
    }
  });

  it.each([[1440, 900], [1920, 1080], [2560, 1440]] as const)("stay on a wide screen, %i x %i", (w, h) => {
    const tr = track(scene(w, h));
    expect(tr.rx + tr.size * 0.6).toBeLessThan(w / 2);
    expect(tr.n).toBe(PICTURES);
  });

  it("are whole at the back and in patches in front, drawn from the back", () => {
    const all = places(track(scene(1440, 900)), 0.03);
    expect(all).toHaveLength(PICTURES);
    expect(all[0]!.gap).toBe(0);
    expect(all.at(-1)!.gap).toBeGreaterThan(0.2);
    expect(all.at(-1)!.size).toBeGreaterThan(all[0]!.size);
  });
});
