import { describe, expect, it } from "vitest";
import {
  RESTORE_SETTLE_MS,
  RESTORE_TIMEOUT_MS,
  activeSection,
  canReach,
  decideScroll,
  readPositions,
  restoreStep,
  withPosition,
  writePositions,
} from "./scroll";

const at = (pathname: string, search = "", hash = "") => ({ pathname, search, hash });

describe("decideScroll", () => {
  it("goes to the top on another route, also on the same page of another run", () => {
    expect(decideScroll("PUSH", at("/runs/a/training"), at("/runs/a/errors"))).toBe("top");
    expect(decideScroll("PUSH", at("/runs"), at("/runs/a"))).toBe("top");
    expect(decideScroll("REPLACE", at("/runs/a"), at("/runs/b"))).toBe("top");
  });

  it("leaves the scroll when only the state of the view changes in the query", () => {
    const base = at("/runs/a/errors", "?epoch=3");
    expect(decideScroll("PUSH", base, at("/runs/a/errors", "?epoch=4"))).toBe("keep");
    expect(decideScroll("REPLACE", base, at("/runs/a/errors", "?epoch=3&sample=9"))).toBe("keep");
    expect(decideScroll("PUSH", at("/runs"), at("/runs", "?dataset=panda"))).toBe("keep");
  });

  it("goes to the top when the mode of Inside changes", () => {
    expect(decideScroll("REPLACE", at("/runs/a/inside"), at("/runs/a/inside", "?mode=bench"))).toBe("top");
    expect(decideScroll("REPLACE", at("/runs/a/inside", "?mode=bench&epoch=2"), at("/runs/a/inside", "?epoch=2"))).toBe("top");
    expect(decideScroll("REPLACE", at("/runs/a/inside", "?mode=bench&epoch=2"), at("/runs/a/inside", "?mode=bench&epoch=3"))).toBe("keep");
  });

  it("restores on back and forward, whatever changed", () => {
    expect(decideScroll("POP", at("/runs/a/errors"), at("/runs/a/training"))).toBe("restore");
    expect(decideScroll("POP", null, at("/runs/a/training"))).toBe("restore");
  });

  it("goes to the anchor when there is one", () => {
    expect(decideScroll("PUSH", at("/predictor"), at("/predictor", "", "#formulas"))).toBe("hash");
    expect(decideScroll("PUSH", at("/runs"), at("/predictor", "", "#formulas"))).toBe("hash");
    expect(decideScroll("PUSH", at("/predictor", "", "#a"), at("/predictor", "", "#a"))).toBe("keep");
    expect(decideScroll("REPLACE", null, at("/predictor", "", "#formulas"))).toBe("hash");
    expect(decideScroll("REPLACE", null, at("/predictor"))).toBe("keep");
  });
});

describe("restoreStep", () => {
  const base = { target: 1500, current: 0, docHeight: 4000, viewport: 768, settledMs: 0, elapsedMs: 100 };
  it("waits while the page is not tall enough for the position", () => {
    expect(restoreStep({ ...base, docHeight: 900 })).toBe("wait");
    expect(canReach(1500, 2268, 768)).toBe(true);
    expect(canReach(1500, 2200, 768)).toBe(false);
  });
  it("scrolls as soon as it reaches, and again if the page moved it", () => {
    expect(restoreStep(base)).toBe("scroll");
    expect(restoreStep({ ...base, current: 1300 })).toBe("scroll");
  });
  it("finishes once it has stayed at the target, or when the time is up", () => {
    expect(restoreStep({ ...base, current: 1500, settledMs: 0 })).toBe("wait");
    expect(restoreStep({ ...base, current: 1500, settledMs: RESTORE_SETTLE_MS })).toBe("done");
    expect(restoreStep({ ...base, docHeight: 900, elapsedMs: RESTORE_TIMEOUT_MS })).toBe("done");
  });
});

describe("saved positions", () => {
  it("round-trips through a storage and ignores what is not a position", () => {
    const store = new Map<string, string>();
    const storage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) };
    expect(readPositions(storage)).toEqual({});
    writePositions(storage, withPosition({}, "k1", 1500.4));
    expect(readPositions(storage)).toEqual({ k1: 1500 });
    store.set("paravit.scroll", JSON.stringify({ a: 3, b: "x", c: null }));
    expect(readPositions(storage)).toEqual({ a: 3 });
    store.set("paravit.scroll", "not json");
    expect(readPositions(storage)).toEqual({});
    expect(readPositions(null)).toEqual({});
  });
  it("keeps only the latest ones", () => {
    let p: Record<string, number> = {};
    for (let i = 0; i < 100; i++) p = withPosition(p, `k${i}`, i);
    expect(Object.keys(p)).toHaveLength(60);
    expect(p["k99"]).toBe(99);
    expect(p["k0"]).toBeUndefined();
  });
});

describe("activeSection", () => {
  it("is the last section whose top has gone past the offset", () => {
    expect(activeSection([300, 900, 1500], 120)).toBe(0);
    expect(activeSection([-400, 80, 1500], 120)).toBe(1);
    expect(activeSection([-1900, -900, 100], 120)).toBe(2);
    expect(activeSection([], 120)).toBe(0);
  });
});
