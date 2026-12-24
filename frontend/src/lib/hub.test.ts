import { describe, expect, it } from "vitest";
import { hubDetail } from "../test/hubFixtures";
import { classBars, declaredSize, hubPictureUrl } from "./hub";

describe("datasets of Hugging Face", () => {
  it("says the declared size as a range", () => {
    expect(declaredSize({ at_least: 1000, at_most: 10_000 })).toBe("1,000 to 10,000");
    expect(declaredSize({ at_least: null, at_most: 1000 })).toBe("Under 1,000");
    expect(declaredSize({ at_least: 1e12, at_most: null })).toMatch(/^Over 1,000,/);
    expect(declaredSize({ at_least: null, at_most: null })).toBe("Not declared");
  });

  it("orders the classes by size, or leaves them as they are without counts", () => {
    const label = hubDetail().labels![0]!;
    expect(classBars(label).map((b) => [b.name, b.share])).toEqual([["tulip", 1], ["rose", 1 / 3]]);
    const bare = { ...label, classes: label.classes.map((c) => ({ ...c, count: null })) };
    expect(classBars(bare).map((b) => [b.name, b.share])).toEqual([["rose", 0], ["tulip", 0]]);
  });

  it("asks this machine for the pictures, never Hugging Face", () => {
    expect(hubPictureUrl("ana/flowers", 2)).toBe("/api/explore/hub/picture?dataset=ana%2Fflowers&k=2");
    expect(hubPictureUrl("ana/flowers", 2, true)).toContain("spread=true");
  });
});
