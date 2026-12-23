import { describe, expect, it } from "vitest";
import { matches } from "./search";

describe("search", () => {
  it("ignores case and accents and asks for every word", () => {
    const fields = ["PANDA", "10 616 biopsias de próstata"];
    expect(matches("prostata", fields)).toBe(true);
    expect(matches("Biopsias panda", fields)).toBe(true);
    expect(matches("biopsias tórax", fields)).toBe(false);
  });
  it("finds everything when it is empty", () => {
    expect(matches("  ", ["x"])).toBe(true);
  });
});
