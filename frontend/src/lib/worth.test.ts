import { describe, expect, it } from "vitest";
import { worthMachine } from "../test/datasetFixtures";
import { themeFor } from "./charts";
import { marksFor, worthOption, worthReading, worthRows } from "./worth";

const theme = themeFor(false);

describe("which run is worth its time", () => {
  it("marks the time at durations a person reads, just around the runs", () => {
    expect(marksFor([90, 6000]).map(([, text]) => text)).toEqual(["1 min", "5 min", "15 min", "1 h", "4 h"]);
    expect(marksFor([3]).map(([, text]) => text)).toEqual(["10 s"]);
    expect(marksFor([900_000]).map(([, text]) => text)).toEqual(["240 h"]);
  });

  it("draws the stairs of the ones worth it, and each run once", () => {
    const o = worthOption(worthMachine(), "QWK", theme) as unknown as {
      xAxis: { min: number; max: number; axisLabel: { customValues: number[]; formatter: (v: number) => string } };
      series: { data: unknown[] }[];
    };
    const [stairs, rest, edge] = o.series;
    expect(stairs!.data).toHaveLength(5);
    expect((stairs!.data as [number, number][]).map(([, y]) => y)).toEqual([0.7, 0.7, 0.84, 0.84, 0.855]);
    expect((rest!.data as { name: string }[]).map((p) => p.name)).toEqual(["w3"]);
    expect((edge!.data as { name: string }[]).map((p) => p.name)).toEqual(["w1", "w2", "w4"]);
    expect(o.xAxis.axisLabel.customValues.map(o.xAxis.axisLabel.formatter)).toEqual(["1 min", "5 min", "15 min", "1 h", "4 h"]);
    expect(o.xAxis.min).toBeCloseTo(Math.log10(60));
    expect(o.xAxis.max).toBeCloseTo(Math.log10(4 * 3600));
  });

  it("does not leave out a run outside the marks", () => {
    const m = worthMachine();
    m.runs[0]!.seconds = 3;
    const { min } = (worthOption(m, "QWK", theme) as { xAxis: { min: number } }).xAxis;
    expect(min).toBeCloseTo(Math.log10(3));
  });

  it("says what the best one costs and what is nearly as good for less", () => {
    expect(worthReading(worthMachine(), 0.02)).toBe("The best one, ViT-B/16, gets to 0.855 in 1 h 40 min. Within 0.02 of it there is ViT-S/16: 0.840 in 10 min, 10 times less.");
    expect(worthReading(worthMachine({ enough: null }), 0.005)).toMatch(/None that takes clearly less stays within 0\.005 of it\.$/);
  });

  it("has the same in a table", () => {
    const { header, rows } = worthRows(worthMachine(), "QWK");
    expect(header.slice(1)).toEqual(["Duration", "QWK", "Worth it"]);
    expect(rows.map((r) => r[3])).toEqual(["yes", "yes", "no", "yes"]);
  });
});
