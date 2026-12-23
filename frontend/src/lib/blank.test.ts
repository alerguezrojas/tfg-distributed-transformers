import { describe, expect, it } from "vitest";
import { blankZoom } from "./blank";

const picture = (side: number, filledRows: number) =>
  Array.from({ length: side * side * 4 }, (_, i) => (Math.floor(i / 4 / side) < filledRows ? 120 : 255));

describe("blankZoom", () => {
  it("brings closer a picture whose content is only at the top", () => {
    expect(blankZoom(picture(8, 2), 8)).toBe(4);
  });
  it("leaves a full, a half full and an empty picture as they are", () => {
    expect(blankZoom(picture(8, 8), 8)).toBe(1);
    expect(blankZoom(picture(8, 4), 8)).toBe(1);
    expect(blankZoom(picture(8, 0), 8)).toBe(1);
  });
});
