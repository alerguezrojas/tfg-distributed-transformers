import { describe, expect, it } from "vitest";
import { launchOptions } from "../test/launchFixtures";
import type { SweepItem } from "./api";
import { initialForm, withStrategy } from "./launch";
import { bestOf, runsOf, settled, splitValues, spread, sweepKeys } from "./sweep";

const item = (value: string, best_val: number | null, over: Partial<SweepItem> = {}): SweepItem => ({
  value, best_val, entry_id: value, state: "finished", job_id: `j${value}`, run_id: `r${value}`, reason: null, metric_name: "AUC", epochs_done: 1, duration_s: 1, ...over,
});

describe("a sweep", () => {
  it("offers the learning rate first and leaves out what the strategy ignores", () => {
    const options = launchOptions();
    const keys = sweepKeys(options, initialForm(options));
    expect(keys[0]).toBe("training.lr");
    expect(new Set(keys).size).toBe(keys.length);
    expect(keys).toContain("batch_size");
    const fixed = { ...options, strategies: options.strategies.map((s) => ({ ...s, fixed_batch_precision: true })) };
    expect(sweepKeys(fixed, withStrategy(initialForm(fixed), fixed, fixed.strategies[0]!.name))).not.toContain("batch_size");
  });

  it("reads the values however they are separated", () => {
    expect(splitValues(" 1e-4, 0.0003;0.001\n0.01 ,")).toEqual(["1e-4", "0.0003", "0.001", "0.01"]);
    expect(splitValues("  ")).toEqual([]);
  });

  it("names a best value only among several finished ones of the same metric, and never on a tie", () => {
    expect(bestOf([item("a", 0.8), item("b", 0.9)])?.value).toBe("b");
    expect(bestOf([item("a", 0.8), item("b", 0.9, { state: "running" })])).toBeNull();
    expect(bestOf([item("a", 0.8), item("b", 0.9, { metric_name: "F1" })])).toBeNull();
    expect(bestOf([item("a", 0.9), item("b", 0.9)])).toBeNull();
  });

  it("gives the sample deviation of the seeds that finished", () => {
    const s = spread([item("1", 0.8), item("2", 0.9), item("3", null, { state: "failed" })])!;
    expect(s.n).toBe(2);
    expect(s.mean).toBeCloseTo(0.85);
    expect(s.sd).toBeCloseTo(0.0707, 4);
    expect(spread([item("1", 0.8)])).toBeNull();
  });

  it("knows its runs and whether something is still to come", () => {
    const left = item("c", null, { state: "waiting", run_id: null });
    expect(runsOf([item("a", 1), left])).toEqual(["ra"]);
    expect(settled([item("a", 1), left])).toBe(false);
    expect(settled([item("a", 1), { ...left, state: "removed" }])).toBe(true);
  });
});
