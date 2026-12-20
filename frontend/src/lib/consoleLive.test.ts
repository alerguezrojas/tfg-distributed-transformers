import { describe, expect, it } from "vitest";
import {
  EMPTY,
  MAX_POINTS,
  RATE_WINDOW,
  addPoint,
  applyUpdate,
  compareRows,
  errorPct,
  medianWithoutFirst,
  mibToGb,
  type StreamEvent,
  type Thinned,
} from "./console";
import { batchSeries, batchTable, gpuSeries } from "./consoleCharts";

const T0 = 1_800_000_000;
const ev = (type: string, dt: number, fields: Record<string, unknown> = {}): StreamEvent => ({ v: 1, type, time: T0 + dt, ...fields });
const start = ev("run_start", 0, { model: "vit_small_patch16_224", epochs: 3, select_metric: "auc", world_size: 1 });
const batch = (epoch: number, b: number, n: number, m: Record<string, number>, dt = 1) => ev("batch", dt, { epoch, batch: b, n_batches: n, metrics: m });
const gpu = (util: number, mem: number) => ({ index: 0, name: "RTX 3060 Ti", util_pct: util, mem_used_mb: mem, mem_total_mb: 8192, power_w: 180, temp_c: 60 });

const NO_PHASES = { prep: null, fwd: null, bwd: null, opt: null, other: null };

describe("series of the live charts", () => {
  it("places each batch at its fractional epoch with its metrics", () => {
    const s = applyUpdate(EMPTY, {
      events: [
        start,
        batch(1, 50, 100, { batch_loss: 0.7, running_loss: 0.8, lr: 1e-4, samples_per_s: 900, step_time_s: 0.07, data_time_s: 0.001 }),
        batch(2, 100, 100, { batch_loss: 0.4 }),
      ],
      log: [],
    });
    expect(s.batches.points).toEqual([
      { x: 0.5, loss: 0.7, running: 0.8, lr: 1e-4, rate: 900, step: 0.07, wait: 0.001, ...NO_PHASES },
      { x: 2, loss: 0.4, running: null, lr: null, rate: null, step: null, wait: null, ...NO_PHASES },
    ]);
    const b = batchSeries(s.batches);
    expect(b.x).toEqual([0.5, 2]);
    expect(batchTable(b, [{ header: "loss", values: b.loss }]).rows).toEqual([["0.500", "0.7000"], ["2.000", "0.4000"]]);
  });

  it("skips a batch it cannot place and does not touch the previous state", () => {
    const before = applyUpdate(EMPTY, { events: [start, batch(1, 1, 10, { batch_loss: 1 })], log: [] });
    const after = applyUpdate(before, { events: [ev("batch", 2, { epoch: 1, batch: 2 })], log: [] });
    expect(after.batches.points).toHaveLength(1);
    const more = applyUpdate(before, { events: [batch(1, 2, 10, { batch_loss: 0.9 })], log: [] });
    expect(before.batches.points).toHaveLength(1);
    expect(more.batches.points).toHaveLength(2);
  });

  it("keeps at most MAX_POINTS at an even density over the whole run", () => {
    const series: Thinned<number> = { points: [], stride: 1, seen: 0 };
    const total = MAX_POINTS * 3 + 7;
    for (let i = 0; i < total; i++) addPoint(series, i);
    expect(series.points.length).toBeLessThanOrEqual(MAX_POINTS);
    expect(series.points[0]).toBe(0);
    const steps = new Set(series.points.slice(1).map((p, i) => p - series.points[i]!));
    expect([...steps]).toEqual([series.stride]);
    expect(series.seen).toBe(total);
  });

  it("turns system samples into the System view's GPU series, from the run's start", () => {
    const s = applyUpdate(EMPTY, {
      events: [start, ev("system", 5, { gpus: [gpu(90, 4000)] }), ev("system", 10, { gpus: [gpu(95, 4200), { ...gpu(10, 500), index: 1, name: "T4" }] }), ev("system", 15, { gpus: [] })],
      log: [],
    });
    expect(s.system.points).toHaveLength(2); // a sample without GPUs adds nothing
    const g = gpuSeries(s.system, s.startTime);
    expect(g).toHaveLength(2);
    expect(g[0]).toMatchObject({ index: 0, name: "RTX 3060 Ti", t_s: [5, 10], util_pct: [90, 95], mem_used_mb: [4000, 4200], mem_total_mb: 8192 });
    expect(g[1]).toMatchObject({ index: 1, name: "T4", t_s: [10], util_pct: [10] });
  });

  it("keeps what each epoch measured", () => {
    const s = applyUpdate(EMPTY, {
      events: [start, ev("epoch_end", 40, { epoch: 1, epoch_time_s: 40, train: { loss: 0.9, samples_per_s: 1100, data_wait_frac: 0.01, gpu_peak_alloc_mb: 2848.3 }, val: { loss: 0.5 } })],
      log: [],
    });
    expect(s.epochPace).toEqual([{ epoch: 1, seconds: 40, trainLoss: 0.9, valLoss: 0.5, rate: 1100, wait: 0.01, peakAllocMb: 2848.3 }]);
  });
});

describe("predicted against measured", () => {
  it("uses the rules of the comparison against real runs", () => {
    expect(medianWithoutFirst([83, 81.4, 81.5])).toBeCloseTo(81.45);
    expect(medianWithoutFirst([83])).toBe(83);
    expect(medianWithoutFirst([null, 0, 50])).toBe(50);
    expect(medianWithoutFirst([])).toBeNull();
    expect(errorPct(110, 100)).toBeCloseTo(10);
    expect(errorPct(1, 0)).toBeNull();
    // max_memory_allocated in MiB against the predictor's decimal GB.
    expect(mibToGb(2848.2998046875)).toBeCloseTo(2.98663, 4);
  });

  it("compares epoch time, images per second and peak memory once epochs have finished", () => {
    const s = applyUpdate(EMPTY, {
      events: [
        start,
        ev("epoch_end", 83, { epoch: 1, epoch_time_s: 83, train: { samples_per_s: 1135.6, gpu_peak_alloc_mb: 2848.3 }, val: {} }),
        ev("epoch_end", 165, { epoch: 2, epoch_time_s: 81.4, train: { samples_per_s: 1157.1, gpu_peak_alloc_mb: 2848.3 }, val: {} }),
        ev("epoch_end", 247, { epoch: 3, epoch_time_s: 81.5, train: { samples_per_s: 1150, gpu_peak_alloc_mb: 2900 }, val: {} }),
      ],
      log: [],
    });
    const rows = compareRows(s, { epochS: 769.2, rate: 1251.1, vramGb: 2.851 });
    const by = Object.fromEntries(rows.map((r) => [r.kind, r]));
    expect(by.epoch).toMatchObject({ measured: 81.45, basis: "epochs", n: 3 });
    expect(by.epoch!.errorPct).toBeCloseTo(((769.2 - 81.45) / 81.45) * 100);
    expect(by.rate!.measured).toBeCloseTo(1153.55);
    expect(by.memory!.measured).toBeCloseTo(mibToGb(2900));
    expect(by.memory!.errorPct).toBeCloseTo(((2.851 - mibToGb(2900)) / mibToGb(2900)) * 100);
  });

  it("before the first epoch, takes the rate from the latest batches and waits for the rest", () => {
    const events = [start, ...Array.from({ length: RATE_WINDOW + 10 }, (_, i) => batch(1, i + 1, 1000, { samples_per_s: i < 10 ? 1 : 1000 }))];
    const rows = compareRows(applyUpdate(EMPTY, { events, log: [] }), { epochS: 80, rate: 1100, vramGb: 3 });
    const by = Object.fromEntries(rows.map((r) => [r.kind, r]));
    expect(by.rate).toMatchObject({ measured: 1000, basis: "batches", n: RATE_WINDOW });
    expect(by.epoch).toMatchObject({ measured: null, errorPct: null, basis: "none", n: 0 });
    expect(by.memory).toMatchObject({ measured: null, basis: "none" });
  });
});
