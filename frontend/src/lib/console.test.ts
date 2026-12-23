import { describe, expect, it } from "vitest";
import {
  EMPTY,
  MAX_LOG_LINES,
  applyUpdate,
  etaSeconds,
  filterTimeline,
  runProgress,
  silenceSeconds,
  type StreamEvent,
} from "./console";

const T0 = 1_800_000_000;
const ev = (type: string, dt: number, fields: Record<string, unknown> = {}): StreamEvent => ({ v: 1, type, time: T0 + dt, ...fields });
const start = ev("run_start", 0, { model: "vit_small_patch16_224", dataset: "medmnist_path", mode: "single", world_size: 1, epochs: 4, select_metric: "auc", devices: ["RTX 3060 Ti"] });

describe("applyUpdate", () => {
  it("reads the header from run_start", () => {
    const s = applyUpdate(EMPTY, { events: [start], log: [] });
    expect(s.header).toEqual({ model: "vit_small_patch16_224", dataset: "medmnist_path", mode: "single", worldSize: 1, devices: ["RTX 3060 Ti"], selectMetric: "auc" });
    expect(s.epochs).toBe(4);
    expect(s.timeline.map((i) => i.kind)).toEqual(["start"]);
  });

  it("follows epochs and batches and keeps the best", () => {
    const s = applyUpdate(EMPTY, {
      events: [
        start,
        ev("epoch_start", 1, { epoch: 1, epochs: 4 }),
        ev("batch", 20, { epoch: 1, batch: 50, n_batches: 100 }),
        ev("epoch_end", 41, { epoch: 1, epoch_time_s: 40, val: { loss: 0.5, auc: 0.9 }, best: 0.9, is_best: true }),
        ev("epoch_start", 42, { epoch: 2, epochs: 4 }),
        ev("epoch_end", 82, { epoch: 2, epoch_time_s: 40, val: { loss: 0.6, auc: 0.88 }, best: 0.9, is_best: false }),
      ],
      log: [],
    });
    expect(s.epoch).toBe(2);
    expect(s.epochSeconds).toEqual([40, 40]);
    expect(s.best).toEqual({ value: 0.9, epoch: 1 });
    const epochs = s.timeline.filter((i) => i.kind === "epoch");
    expect(epochs.map((i) => [i.epoch, i.value, i.loss, i.best])).toEqual([
      [1, 0.9, 0.5, true],
      [2, 0.88, 0.6, false],
    ]);
  });

  it("does not change the state it was given", () => {
    const before = applyUpdate(EMPTY, { events: [start], log: [] });
    const copy = structuredClone(before);
    applyUpdate(before, { events: [ev("epoch_start", 1, { epoch: 1 })], log: [{ n: 1, text: "x", anomaly: false }] });
    expect(before).toEqual(copy);
  });

  it("numbers timeline items across updates", () => {
    const a = applyUpdate(EMPTY, { events: [start], log: [] });
    const b = applyUpdate(a, { events: [ev("alert", 5, { level: "critical", code: "nan_loss", message: "NaN" })], log: [] });
    expect(b.timeline.map((i) => i.key)).toEqual([0, 1]);
    expect(b.timeline[1]).toMatchObject({ kind: "alert", level: "critical", code: "nan_loss", message: "NaN" });
  });

  it("keeps the last log lines and counts anomalies", () => {
    const lines = Array.from({ length: MAX_LOG_LINES + 10 }, (_, k) => ({ n: k + 1, text: `l${k + 1}`, anomaly: k === 3 || k === MAX_LOG_LINES + 5 }));
    const s = applyUpdate(EMPTY, { events: [], log: lines });
    expect(s.log).toHaveLength(MAX_LOG_LINES);
    expect(s.log[0]!.n).toBe(11);
    expect(s.anomalies).toBe(1);
  });

  it("records the end and inspection markers", () => {
    const s = applyUpdate(EMPTY, {
      events: [start, ev("layers", 3, { epoch: 1 }), ev("heartbeat", 30, { elapsed_s: 30 }), ev("run_end", 60, { status: "failed", error: "CUDA out of memory" })],
      log: [],
    });
    expect(s.timeline.map((i) => i.kind)).toEqual(["start", "inspect", "end"]);
    expect(s.end).toEqual({ status: "failed", error: "CUDA out of memory", time: T0 + 60 });
    expect(s.lastTime).toBe(T0 + 60);
  });

  it("keeps why the run stopped early", () => {
    const stop = (fields: Record<string, unknown>) =>
      applyUpdate(EMPTY, { events: [start, ev("early_stop", 90, { epoch: 2, best: 0.8, ...fields })], log: [] }).timeline.at(-1);
    expect(stop({ reason: "time_budget" })).toMatchObject({ kind: "stop", epoch: 2, code: "time_budget" });
    expect(stop({})?.code).toBeUndefined();
  });

  it("reads the GPUs of the latest system sample", () => {
    const s = applyUpdate(EMPTY, {
      events: [ev("system", 5, { gpus: [{ name: "RTX 3060 Ti", util_pct: 97, mem_used_mb: 5000, mem_total_mb: 8192, power_w: 190, temp_c: 70 }] })],
      log: [],
    });
    expect(s.gpus).toEqual([{ name: "RTX 3060 Ti", util: 97, memUsedMb: 5000, memTotalMb: 8192, powerW: 190, tempC: 70 }]);
  });
});

describe("progress and ETA", () => {
  const midway = applyUpdate(EMPTY, {
    events: [
      start,
      ev("epoch_start", 0, { epoch: 1, epochs: 4 }),
      ev("epoch_end", 40, { epoch: 1, epoch_time_s: 40, val: {} }),
      ev("epoch_start", 40, { epoch: 2, epochs: 4 }),
      ev("batch", 60, { epoch: 2, batch: 50, n_batches: 100 }),
    ],
    log: [],
  });

  it("counts the share of the current epoch", () => {
    expect(runProgress(midway)).toBeCloseTo(1.5 / 4);
    expect(etaSeconds(midway, T0 + 60)).toBeCloseTo(2.5 * 40);
  });

  it("uses the current epoch's pace before any epoch ends", () => {
    const first = applyUpdate(EMPTY, { events: [start, ev("epoch_start", 0, { epoch: 1, epochs: 4 }), ev("batch", 10, { epoch: 1, batch: 25, n_batches: 100 })], log: [] });
    expect(etaSeconds(first, T0 + 10)).toBeCloseTo(3.75 * 40);
  });

  it("says nothing it cannot know", () => {
    expect(etaSeconds(EMPTY, T0)).toBeNull();
    expect(runProgress(EMPTY)).toBeNull();
    const ended = applyUpdate(midway, { events: [ev("run_end", 70, { status: "interrupted" })], log: [] });
    expect(etaSeconds(ended, T0 + 70)).toBeNull();
    expect(runProgress(ended)).toBeCloseTo(0.25);
    expect(silenceSeconds(ended, T0 + 100)).toBeNull();
    expect(silenceSeconds(midway, T0 + 100)).toBe(40);
  });
});

describe("filterTimeline", () => {
  it("keeps start and end whatever the filter", () => {
    const s = applyUpdate(EMPTY, {
      events: [start, ev("epoch_end", 1, { epoch: 1, val: {} }), ev("alert", 2, { level: "warning" }), ev("xray", 3, { epoch: 1 }), ev("run_end", 4, { status: "completed" })],
      log: [],
    });
    const kinds = (f: Parameters<typeof filterTimeline>[1]) => filterTimeline(s.timeline, f).map((i) => i.kind);
    expect(kinds({ epochs: false, alerts: false, inspect: false })).toEqual(["start", "end"]);
    expect(kinds({ epochs: true, alerts: true, inspect: false })).toEqual(["start", "epoch", "alert", "end"]);
    expect(kinds({ epochs: false, alerts: false, inspect: true })).toEqual(["start", "inspect", "end"]);
  });
});

describe("reset and anomalies", () => {
  it("starts the events over when the file was replaced, keeping the log", () => {
    const a = applyUpdate(EMPTY, { events: [start, ev("epoch_start", 1, { epoch: 1 })], log: [{ n: 1, text: "x", anomaly: true }] });
    const b = applyUpdate(a, { events: [ev("run_start", 100, { epochs: 2 })], log: [], reset: true });
    expect(b.timeline.map((i) => i.kind)).toEqual(["start"]);
    expect(b.epoch).toBeNull();
    expect(b.epochs).toBe(2);
    expect(b.log).toHaveLength(1);
  });

  it("counts the anomalies of the lines it keeps", () => {
    const first = applyUpdate(EMPTY, { events: [], log: [{ n: 1, text: "OOM", anomaly: true }] });
    const lines = Array.from({ length: MAX_LOG_LINES }, (_, k) => ({ n: k + 2, text: "ok", anomaly: false }));
    expect(applyUpdate(first, { events: [], log: lines }).anomalies).toBe(0);
  });
});
