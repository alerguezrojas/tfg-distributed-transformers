import { describe, expect, it } from "vitest";
import { moveFrom, restAt } from "./coverStops";

const STOPS = [
  { top: 0, height: 900 },
  { top: 900, height: 900 },
  { top: 1800, height: 6000 },
];
/** On a small window what the app does is taller than the screen. */
const TALL = [
  { top: 0, height: 600 },
  { top: 600, height: 1000 },
  { top: 1600, height: 6000 },
];

describe("the stops of the root page", () => {
  it("takes one gesture from one to the next, however small it is", () => {
    expect(moveFrom(STOPS, 0, 900, 3)).toBe(900);
    expect(moveFrom(STOPS, 900, 900, 100)).toBe(1800);
    expect(moveFrom(STOPS, 1800, 900, -100)).toBe(900);
    expect(moveFrom(STOPS, 900, 900, -100)).toBe(0);
    expect(moveFrom(STOPS, 0, 900, -100)).toBe("free");
  });

  it("leaves the list free, and stops at its head on the way up", () => {
    expect(moveFrom(STOPS, 1800, 900, 100)).toBe("free");
    expect(moveFrom(STOPS, 2500, 900, -100)).toBe("free");
    expect(moveFrom(STOPS, 1850, 900, -100)).toBe(1800);
  });

  it("lets a part taller than the screen be read to its end", () => {
    expect(moveFrom(TALL, 600, 600, 100)).toBe("free");
    expect(moveFrom(TALL, 950, 600, 100)).toBe(1000);
    expect(moveFrom(TALL, 1000, 600, 100)).toBe(1600);
    expect(moveFrom(TALL, 1600, 600, -100)).toBe(1000);
    expect(moveFrom(TALL, 900, 600, -100)).toBe("free");
    expect(moveFrom(TALL, 650, 600, -100)).toBe(600);
  });

  it("rests where what has the focus is still seen", () => {
    expect(restAt(STOPS, 864, 900)).toBe(900);
    expect(restAt(STOPS, 864, 900, { top: 866, height: 24 })).toBe(0);
    expect(restAt(STOPS, 864, 900, { top: 1200, height: 24 })).toBe(900);
  });

  it("does not rest halfway", () => {
    expect(restAt(STOPS, 300, 900)).toBe(0);
    expect(restAt(STOPS, 1500, 900)).toBe(1800);
    expect(restAt(STOPS, 900, 900)).toBeNull();
    expect(restAt(STOPS, 2345, 900)).toBeNull();
    expect(restAt(TALL, 800, 600)).toBeNull();
    expect(restAt(TALL, 1200, 600)).toBe(1000);
  });
});
