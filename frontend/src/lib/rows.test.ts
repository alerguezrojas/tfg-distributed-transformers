import { describe, expect, it } from "vitest";
import { isFolded, visibleRows } from "./rows";

const rows = Array.from({ length: 20 }, (_, i) => i);

describe("visibleRows", () => {
  it("shows the first rows when there are many more", () => {
    expect(visibleRows(rows, false, 10)).toHaveLength(10);
    expect(isFolded(20, 10)).toBe(true);
  });
  it("shows everything when expanded", () => {
    expect(visibleRows(rows, true, 10)).toHaveLength(20);
  });
  it("does not fold to hide only a few rows", () => {
    expect(visibleRows(rows.slice(0, 13), false, 10)).toHaveLength(13);
    expect(isFolded(13, 10)).toBe(false);
    expect(visibleRows(rows.slice(0, 14), false, 10)).toHaveLength(10);
    expect(isFolded(14, 10)).toBe(true);
  });
});
