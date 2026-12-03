import { describe, expect, it } from "vitest";
import { EPOCH_MAP, HEATMAP } from "../test/fixtures";
import { epochCells, epochMapOption } from "./insideCharts";
import { readFileSync } from "node:fs";
import { DARK, heatData, heatmapOption, LIGHT, type ChartTheme } from "./charts";

describe("heatData", () => {
  it("plots log10 and skips missing and non-positive values on a log scale", () => {
    const { cells, min, max } = heatData(HEATMAP);
    expect(cells).toHaveLength(4); // null and 0 are left out
    expect(cells[0]).toEqual([0, 0, -1, 0.1]);
    expect(min).toBeCloseTo(-3);
    expect(max).toBeCloseTo(-0.69897, 4);
  });

  it("keeps raw values on a linear scale", () => {
    const { cells } = heatData({ ...HEATMAP, log: false });
    expect(cells).toHaveLength(5); // only the null is left out
    expect(cells[0]?.[2]).toBe(0.1);
  });

  it("uses a fixed 0-1 range for unit metrics", () => {
    expect(heatData({ ...HEATMAP, log: false, unit_range: true })).toMatchObject({ min: 0, max: 1 });
  });

  it("gives a flat series a non-empty range", () => {
    const flat = { ...HEATMAP, log: false, z: [[2, 2]], y: ["a"], x: [0.5, 1.5] };
    const { min, max } = heatData(flat);
    expect(max - min).toBeGreaterThan(0);
  });
});

describe("heatmapOption", () => {
  it("lists the layers top to bottom and labels columns by epoch", () => {
    const opt = heatmapOption(HEATMAP, LIGHT) as {
      yAxis: { data: string[]; inverse: boolean };
      xAxis: { data: string[] };
    };
    expect(opt.yAxis.data).toEqual(["blocks.0", "blocks.1"]);
    expect(opt.yAxis.inverse).toBe(true);
    expect(opt.xAxis.data).toEqual(["1", "2", "3"]);
  });
});

describe("epochCells", () => {
  it("plots log10 of the values and skips missing and non-positive ones", () => {
    const { cells, min } = epochCells(EPOCH_MAP, "values");
    expect(cells).toHaveLength(4);
    expect(cells[0]).toEqual([0, 0, -1, 0.1, 0]);
    expect(min).toBeCloseTo(-3);
  });

  it("plots the change on a range symmetric around zero", () => {
    const { cells, min, max } = epochCells(EPOCH_MAP, "change");
    expect(cells.map((c) => c[2])).toEqual([0, -1, -2, 0]);
    expect([min, max]).toEqual([-2, 2]);
  });

  it("builds an option with the epochs as columns and the layers as rows", () => {
    const o = epochMapOption(EPOCH_MAP, "change", LIGHT) as { xAxis: { data: string[] }; yAxis: { data: string[] } };
    expect(o.xAxis.data).toEqual(["1", "2", "3"]);
    expect(o.yAxis.data).toEqual(["blocks.0", "blocks.1"]);
  });
});

describe("tokens of index.css and palettes of charts.ts", () => {
  const css = readFileSync("src/index.css", "utf8") // vitest runs from frontend/;
  // Canvas cannot read CSS variables, so the palettes repeat them: they must stay equal.
  const block = (open: string): Record<string, string> => {
    const start = css.indexOf(open);
    const body = css.slice(css.indexOf("{", start) + 1, css.indexOf("}", start));
    return Object.fromEntries([...body.matchAll(/--([\w-]+):\s*(#[0-9a-fA-F]{6})/g)].map((m) => [m[1]!, m[2]!.toLowerCase()]));
  };
  const check = (tokens: Record<string, string>, t: ChartTheme) => {
    expect(t.ink).toBe(tokens["ink"]);
    expect(t.ink2).toBe(tokens["ink-2"]);
    expect(t.ink3).toBe(tokens["ink-3"]);
    expect(t.rule).toBe(tokens["rule"]);
    expect(t.ruleStrong).toBe(tokens["rule-strong"]);
    expect(t.surface).toBe(tokens["surface"]);
    expect(t.surface2).toBe(tokens["surface-2"]);
    expect(t.series).toEqual([1, 2, 3, 4].map((i) => tokens[`series-${i}`]));
  };

  it("light palette equals the :root tokens", () => check(block(":root {"), LIGHT));
  it("dark palette equals the data-theme=dark tokens", () => check(block(':root[data-theme="dark"]'), DARK));
  it("the system-dark media block repeats the forced-dark one", () => {
    const media = block(':root:not([data-theme="light"])');
    expect(media).toEqual(block(':root[data-theme="dark"]'));
  });
});
