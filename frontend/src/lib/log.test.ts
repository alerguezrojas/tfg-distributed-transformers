import { describe, expect, it } from "vitest";
import { isIssue, matchPositions, nextIssue, stepWrap, type LogLine } from "./log";

const lines: LogLine[] = ["start", "[INFO] epoch 1", "[WARN] loss spike", "epoch 2", "Traceback (most recent call last):", "[ERROR] out of memory", "done"].map((text, i) => ({ n: i + 10, text }));

describe("log navigation", () => {
  it("recognises warnings, errors and tracebacks", () => {
    expect(lines.filter((l) => isIssue(l.text)).map((l) => l.n)).toEqual([12, 14, 15]);
    expect(isIssue("a [WARNING] x")).toBe(true);
    expect(isIssue("warn in lowercase")).toBe(false);
  });

  it("finds the next and previous issue without wrapping", () => {
    expect(nextIssue(lines, -1, 1)).toBe(2);
    expect(nextIssue(lines, 2, 1)).toBe(4);
    expect(nextIssue(lines, 5, 1)).toBe(-1);
    expect(nextIssue(lines, -1, -1)).toBe(5);
    expect(nextIssue(lines, 4, -1)).toBe(2);
    expect(nextIssue(lines, 2, -1)).toBe(-1);
    expect(nextIssue([], -1, 1)).toBe(-1);
  });

  it("lists the positions that match a term, case-insensitive, none without a term", () => {
    expect(matchPositions(lines, "EPOCH")).toEqual([1, 3]);
    expect(matchPositions(lines, "  ")).toEqual([]);
    expect(matchPositions(lines, "nothing here")).toEqual([]);
  });

  it("steps through the matches and wraps around", () => {
    expect(stepWrap(-1, 3, 1)).toBe(0);
    expect(stepWrap(-1, 3, -1)).toBe(2);
    expect(stepWrap(2, 3, 1)).toBe(0);
    expect(stepWrap(0, 3, -1)).toBe(2);
    expect(stepWrap(0, 0, 1)).toBe(-1);
  });
});
