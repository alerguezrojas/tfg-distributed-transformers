import { describe, expect, it } from "vitest";
import { exploreFamilies } from "../test/exploreFixtures";
import { attentionOf, outlineColumns, pickFamilies } from "./families";

describe("the families of timm", () => {
  const { families } = exploreFamilies();
  const keys = (...how: [string, "popular" | "top1" | "name", "all" | "some" | "none" | null]) => pickFamilies(families, ...how).map((f) => f.key);

  it("are told apart by the attention of the network drawn; without an outline nothing is said", () => {
    expect(families.map((f) => attentionOf(f.outline))).toEqual(["all", "none", "some", null]);
    expect(keys("", "popular", "all")).toEqual(["vision_transformer"]);
  });

  it("are searched by name and by what they are, and ordered", () => {
    expect(keys("classic", "popular", null)).toEqual(["resnet"]);
    expect(keys("", "name", null)).toEqual(["maxxvit", "crossvit", "resnet", "vision_transformer"]);
  });

  it("draw one column per block, thinned when they are too many", () => {
    const run = { blocks: 30, grid: 14, channels: 8, attention: true };
    expect(outlineColumns([run, { ...run, grid: 7 }], 100)).toHaveLength(60);
    const few = outlineColumns([run, { ...run, grid: 7 }], 10);
    expect(few.map((r) => r.grid)).toEqual([14, 14, 14, 14, 14, 7, 7, 7, 7, 7]);
  });
});
