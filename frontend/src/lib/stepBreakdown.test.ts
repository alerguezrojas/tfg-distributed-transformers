import { describe, expect, it } from "vitest";
import { EMPTY, applyUpdate, type StreamEvent } from "./console";
import { STEP_PARTS, batchSeries, hasPhases, stepPartsMs, stepSplit } from "./consoleCharts";

const T0 = 1_800_000_000;
const batchEv = (b: number, m: Record<string, number>): StreamEvent => ({ v: 1, type: "batch", time: T0 + b, epoch: 1, batch: b, n_batches: 1000, metrics: m });
// 100 ms of wait and a 200 ms step: 20 prep + 60 fwd + 80 bwd + 30 opt + 10 other.
const full = { data_time_s: 0.1, step_time_s: 0.2, prep_time_s: 0.02, fwd_time_s: 0.06, bwd_time_s: 0.08, opt_time_s: 0.03, other_time_s: 0.01 };
const series = (events: StreamEvent[]) => batchSeries(applyUpdate(EMPTY, { events, log: [] }).batches);

describe("step breakdown", () => {
  it("reads the phases of the batch events and converts them to ms", () => {
    const b = series([batchEv(1, full)]);
    expect(b.bwd).toEqual([0.08]);
    const ms = stepPartsMs(b);
    expect(ms.wait[0]).toBeCloseTo(100);
    expect(ms.opt[0]).toBeCloseTo(30);
  });

  it("splits the step by the median of the latest batches, adding up to 100 %", () => {
    const b = series([1, 2, 3].map((i) => batchEv(i, full)));
    const split = stepSplit(b)!;
    expect(split.n).toBe(3);
    expect(split.parts.map((p) => p.part)).toEqual([...STEP_PARTS]);
    expect(split.parts.reduce((a, p) => a + p.pct, 0)).toBeCloseTo(100);
    expect(split.parts.find((p) => p.part === "wait")!.pct).toBeCloseTo(100 * (100 / 300));
    expect(split.parts.find((p) => p.part === "bwd")!.ms).toBeCloseTo(80);
  });

  it("takes only the window of the latest batches", () => {
    const slow = { ...full, fwd_time_s: 5 };
    const b = series([1, 2, 3].map((i) => batchEv(i, slow)).concat([4, 5].map((i) => batchEv(i, full))));
    const fwd = (w: number) => stepSplit(b, w)!.parts.find((p) => p.part === "fwd")!.ms;
    expect(fwd(2)).toBeCloseTo(60);
    expect(stepSplit(b, 2)!.n).toBe(2);
    expect(fwd(5)).toBeCloseTo(5000); // 3 de 5 son lentos: la mediana es lenta
  });

  it("an old run has no phases and no split", () => {
    const b = series([batchEv(1, { data_time_s: 0.1, step_time_s: 0.2 })]);
    expect(hasPhases(b)).toBe(false);
    expect(stepSplit(b)).toBeNull();
  });

  it("skips the batches that lack part of the split", () => {
    const b = series([batchEv(1, { data_time_s: 0.1, step_time_s: 0.2 }), batchEv(2, full)]);
    expect(hasPhases(b)).toBe(true);
    expect(stepSplit(b)!.n).toBe(1);
  });
});
