import { describe, expect, it } from "vitest";
import { benchmark, prediction, quality, scaling } from "../test/predictorFixtures";
import { DARK, LIGHT } from "./charts";
import { benchmarkRows, lrSweepOption, priorOption, priorRows, runsTable, scalingRows, scatterOption, speedupOption, throughputOption, traceNames, vramOption } from "./predictorCharts";

type Series = { id?: string; name?: string; data?: unknown[]; type?: string };
const series = (o: unknown) => (o as { series: Series[] }).series;

describe("expected quality", () => {
  it("draws the validation curve, the dotted training one and the band around it", () => {
    const s = series(priorOption(quality(), LIGHT));
    expect(s.map((x) => x.id)).toEqual(["band-lo", "band-hi", "train", "val"]);
    // The band is two stacked lines: the lower edge and the width above it (twice the band).
    const lo = s[0]!.data as [number, number][];
    const width = s[1]!.data as [number, number][];
    expect(lo[1]![1]).toBeCloseTo(0.4 - 0.02);
    expect(width[1]![1]).toBeCloseTo(0.04);
  });

  it("keeps the band inside 0 to 1 and lists the curve as a table", () => {
    const q = { ...quality(), band: 0.5 };
    expect((series(priorOption(q, DARK))[0]!.data as [number, number][])[0]![1]).toBe(0);
    expect(priorRows(quality()).rows[0]).toEqual(["1", "0.200", "0.250"]);
  });
});

describe("scaling", () => {
  it("compares the predicted speedup with perfect scaling", () => {
    const s = series(speedupOption(scaling(), LIGHT));
    expect(s.map((x) => x.name)).toEqual(["Perfect scaling", "Predicted"]);
    expect((s[0]!.data as [string, number][]).map((p) => p[1])).toEqual([1, 2, 4, 8]);
    expect((s[1]!.data as [string, number][]).map((p) => p[1])).toEqual([1, 1.91, 3.51, 4.14]);
  });

  it("writes the table with the unit that reads best and marks what does not fit", () => {
    const s = scaling();
    s.points[3] = { ...s.points[3]!, fits: false };
    const rows = scalingRows(s).rows;
    expect(rows[0]).toEqual(["1", "3.3 min", "1.00x", "100 %", "compute", "7.0", "60"]);
    expect(rows[3]![5]).toBe("7.0 (does not fit)");
  });
});

describe("benchmark", () => {
  it("draws one bar per batch that fits and trace, and leaves out the batches that ran out of memory", () => {
    const b = benchmark();
    const s = series(throughputOption(b, LIGHT));
    expect(s).toHaveLength(1);
    expect(s[0]!.data).toEqual([40, 71]);
    expect(traceNames(b)).toEqual([{ name: "off", index: 0 }]);
  });

  it("marks the free memory of the card on the memory chart", () => {
    const line = (series(vramOption(benchmark(), LIGHT))[0] as unknown as { markLine: { data: { yAxis: number }[] } }).markLine;
    expect(line.data).toEqual([{ yAxis: 14.5 }]);
  });

  it("lists every measurement, the memory failures too", () => {
    const t = benchmarkRows(benchmark());
    expect(t.rows).toHaveLength(3);
    expect(t.rows[2]).toEqual(["64", "off", "-", "-", "-", "-", "no"]);
  });
});

describe("predicted against measured", () => {
  const names = new Map([["a", "Run A"]]);
  it("puts runs with both numbers on log axes with the diagonal, and tells calibration from validation", () => {
    const rows = [prediction("a"), prediction("b", { kind: "calibration (in-sample)" }), prediction("c", { predicted_s: null, measured_s: 90, error_pct: null })];
    const s = series(scatterOption(rows, names, LIGHT));
    expect(s.map((x) => x.name)).toEqual(["Perfect prediction", "Validation", "Calibration"]);
    expect(s[1]!.data).toHaveLength(1);
    expect(s[2]!.data).toHaveLength(1);
    const o = scatterOption(rows, names, LIGHT) as { xAxis: { type: string; min: number; max: number } };
    expect(o.xAxis.type).toBe("log");
    expect(o.xAxis.min).toBeLessThanOrEqual(100);
    expect(o.xAxis.max).toBeGreaterThanOrEqual(120);
  });

  it("lists every run, with the reason a run has no error", () => {
    const t = runsTable([prediction("a"), prediction("z", { gpu: null, predicted_s: null, error_pct: null })], names);
    expect(t.rows[0]).toEqual(["Run A", "Tesla T4", "120.0", "+20 %", "-", "-", "100.0", "validation (out-of-sample)"]);
    expect(t.rows[1]![0]).toBe("z");
    expect(t.rows[1]!.slice(2, 7)).toEqual(["-", "-", "-", "-", "100.0"]);
  });
});

it("marks the suggested learning rate on the sweep, and nothing when there is none", () => {
  const s = { pretrained: true, suggested_lr: 1e-3, min_loss_lr: 1e-2, diverged_lr: null, suggested_batch: null, noise_images: null, lr_curve: [{ x: 1e-7, loss: 0.7 }, { x: 1e-3, loss: 0.5 }], steps: [] };
  const marked = (x: typeof s | (Omit<typeof s, "suggested_lr"> & { suggested_lr: null })) =>
    (lrSweepOption(x, LIGHT).series as { data: unknown[] }[])[0]!.data.filter((d) => !Array.isArray(d));
  expect(marked(s)).toEqual([expect.objectContaining({ value: [1e-3, 0.5] })]);
  expect(marked({ ...s, suggested_lr: null })).toEqual([]);
});
