import { describe, expect, it } from "vitest";
import { fitsSticky } from "./sticky";

describe("fitsSticky", () => {
  it("is the room under the bars minus the air around the block", () => {
    expect(fitsSticky(600, 768, 100)).toBe(true);
    expect(fitsSticky(994, 768, 100)).toBe(false);
    expect(fitsSticky(636, 768, 100)).toBe(true);
    expect(fitsSticky(637, 768, 100)).toBe(false);
  });
});
