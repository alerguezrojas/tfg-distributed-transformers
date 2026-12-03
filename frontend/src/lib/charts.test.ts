import { describe, expect, it } from "vitest";
import { EPOCH_MAP, HEATMAP } from "../test/fixtures";
import { epochCells, epochMapOption } from "./insideCharts";
import { readFileSync } from "node:fs";
import { DARK, DENSE_COLUMNS, heatData, heatmapOption, heatSeries, LIGHT, lossOption, type ChartTheme } from "./charts";
import { runDetail } from "../test/fixtures";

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

describe("contrast of the text tokens", () => {
  const css = readFileSync("src/index.css", "utf8");
  const lum = (hex: string) => {
    const [r, g, b] = [1, 3, 5].map((i) => {
      const c = parseInt(hex.slice(i, i + 2), 16) / 255;
      return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
    }) as [number, number, number];
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const ratio = (a: string, b: string) => {
    const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x) as [number, number];
    return (hi + 0.05) / (lo + 0.05);
  };
  const pick = (open: string, name: string) => {
    const start = css.indexOf(open);
    const body = css.slice(css.indexOf("{", start) + 1, css.indexOf("}", start));
    return new RegExp(`--${name}:\\s*(#[0-9a-fA-F]{6})`).exec(body)![1]!;
  };
  it.each([
    ["light", ":root {"],
    ["dark", ':root[data-theme="dark"]'],
  ])("ink-3 reaches 4.5:1 on page, surface and surface-2 (%s)", (_n, open) => {
    for (const bg of ["page", "surface", "surface-2"]) {
      expect(ratio(pick(open, "ink-3"), pick(open, bg))).toBeGreaterThanOrEqual(4.5);
    }
  });
});

describe("charts shape", () => {
  it("heatmaps with many columns have contiguous cells", () => {
    const border = (cols: number) => (heatSeries(LIGHT, [], cols)[0]!.itemStyle as { borderWidth: number }).borderWidth;
    expect(border(DENSE_COLUMNS)).toBe(1);
    expect(border(DENSE_COLUMNS + 1)).toBe(0);
  });

  it("curves draw the best epoch as a line labelled best", () => {
    const opt = lossOption(runDetail(), LIGHT) as { series: { markLine?: { data: { xAxis: number }[]; label: { formatter: string } } }[] };
    expect(opt.series[0]?.markLine?.data[0]?.xAxis).toBe(3);
    expect(opt.series[0]?.markLine?.label.formatter).toBe("best");
  });
});
