import { describe, expect, it } from "vitest";
import { benchProgress, benchStep, parseSizes } from "./benchmark";

describe("the batch sizes typed", () => {
  it("reads them in any order and separator, without repeats", () => {
    expect(parseSizes("64, 16;32 16")).toEqual([16, 32, 64]);
  });
  it("refuses what is not a batch size, none at all and more than eight", () => {
    expect(["", "a", "16.5", "0", "-4", "1e3", "5000", "1 2 3 4 5 6 7 8 9"].map(parseSizes)).toEqual(Array(8).fill(null));
  });
});

describe("how far a benchmark is", () => {
  it("counts the measurement in course and leaves room for the report", () => {
    expect(benchProgress({ step: 0, steps: 0 })).toBe(0);
    expect(benchProgress({ step: 3, steps: 3 })).toBe(0.75);
    expect(benchStep({ step: 0, steps: 0, batch: null })).toBe("Loading the model and measuring the disk");
    expect(benchStep({ step: 2, steps: 3, batch: 32 })).toBe("Batch of 32, measurement 2 of 3");
  });
});
