import { describe, expect, it } from "vitest";
import { EPOCH_MAP, HEATMAP } from "../test/fixtures";
import { epochCells, epochMapOption, histogramOption } from "./insideCharts";
import { shownEpochsNote } from "../components/inside/HistogramsView";
import { readFileSync } from "node:fs";
import { DARK, DENSE_COLUMNS, fmtValue, heatData, heatmapOption, heatSeries, LIGHT, lossOption, lossShadeFrom, metricOption, scaleTicks, type ChartTheme } from "./charts";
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
    expect(t.ruleSoft).toBe(tokens["rule-soft"]);
    expect(t.accent).toBe(tokens["accent"]);
    expect(t.valLoss).toBe(tokens["val-loss"]);
    expect(t.train).toBe(tokens["train"]);
    expect(t.ruleStrong).toBe(tokens["rule-strong"]);
    expect(t.surface).toBe(tokens["surface"]);
    expect(t.surface2).toBe(tokens["surface-2"]);
    expect(t.series).toEqual([1, 2, 3, 4, 5, 6].map((i) => tokens[`series-${i}`]));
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
  const THEMES = [
    ["light", ":root {"],
    ["dark", ':root[data-theme="dark"]'],
  ] as const;
  it.each(THEMES)("ink and ink-2 reach 4.5:1 on page, surface and surface-2 (%s)", (_n, open) => {
    for (const fg of ["ink", "ink-2", "ink-3", "accent"]) {
      for (const bg of ["page", "surface", "surface-2"]) {
        expect(ratio(pick(open, fg), pick(open, bg)), `${fg} on ${bg}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });
  it.each(THEMES)("state text reaches 4.5:1 on its soft tint, and the dark block's text on it (%s)", (_n, open) => {
    for (const [fg, bg] of [
      ["good", "good-soft"],
      ["warning", "warning-soft"],
      ["critical", "critical-soft"],
      ["accent", "accent-soft"],
      ["ink-2", "surface-2"],
      ["slab-ink", "slab"],
      ["slab-ink-2", "slab"],
    ]) {
      expect(ratio(pick(open, fg!), pick(open, bg!)), `${fg} on ${bg}`).toBeGreaterThanOrEqual(4.5);
    }
  });
  it.each(THEMES)("the curves are visible on the surface, 3:1 (%s)", (_n, open) => {
    for (const line of ["accent", "val-loss", "train"]) {
      expect(ratio(pick(open, line), pick(open, "surface")), line).toBeGreaterThanOrEqual(3);
    }
  });
});

describe("charts shape", () => {
  it("heatmaps with many columns have contiguous cells", () => {
    const border = (cols: number) => (heatSeries(LIGHT, [], cols)[0]!.itemStyle as { borderWidth: number }).borderWidth;
    expect(border(DENSE_COLUMNS)).toBe(1);
    expect(border(DENSE_COLUMNS + 1)).toBe(0);
  });

  it("the metric curve marks the best epoch with a point carrying its value", () => {
    const d = runDetail();
    d.curves.push({ epoch: 3, train_loss: 0.3, val_loss: 0.5, val_metric: 0.915, epoch_time_s: 2 });
    const opt = metricOption(d, LIGHT) as unknown as {
      series: { markPoint?: { data: { coord: number[] }[]; label: { formatter: string } }; markLine?: { data: { xAxis: number }[] } }[];
    };
    expect(opt.series[0]?.markPoint?.data[0]?.coord).toEqual([3, 0.915]);
    expect(opt.series[0]?.markPoint?.label.formatter).toBe("0.915");
    expect(opt.series[0]?.markLine?.data[0]?.xAxis).toBe(3);
  });

  it("the loss curves are validation in pink and training dashed in grey, with no best marker", () => {
    const opt = lossOption(runDetail(), LIGHT) as unknown as {
      series: { name: string; color: string; lineStyle: { type: unknown }; markPoint?: unknown; markArea?: unknown }[];
    };
    expect(opt.series.map((s) => [s.name, s.color])).toEqual([
      ["Validation", LIGHT.valLoss],
      ["Train", LIGHT.train],
    ]);
    expect(opt.series[1]?.lineStyle.type).toEqual([6, 6]);
    expect(opt.series[0]?.markPoint).toBeUndefined();
    expect(opt.series[0]?.markArea).toBeUndefined();
  });

  it("the loss curve shades from the given epoch to the last one", () => {
    const opt = lossOption(runDetail(), LIGHT, 1) as unknown as { series: { markArea?: { data: { xAxis: number }[][] } }[] };
    expect(opt.series[0]?.markArea?.data[0]?.map((p) => p.xAxis)).toEqual([1, 3]);
  });
});

describe("lossShadeFrom", () => {
  const curve = (vals: number[]) => vals.map((v, i) => ({ epoch: i + 1, train_loss: 1, val_loss: v, val_metric: 0.5, epoch_time_s: 1 }));
  const detail = (problems: string[], vals: number[]) => ({
    curves: curve(vals),
    verdict: { ...runDetail().verdict, problems, problem_levels: problems.map(() => "info") },
  });

  it("starts at the epoch the verdict names when the validation loss really ends higher", () => {
    const d = detail(["Validation loss rose from epoch 3 and diverged at epoch 4, while the metric kept improving"], [1, 0.8, 0.7, 1.2, 2]);
    expect(lossShadeFrom(d)).toBe(3);
  });

  it("understands the overfitting wording ('since epoch N')", () => {
    expect(lossShadeFrom(detail(["Overfitting since epoch 2 (val loss up 3 epochs while train loss falls)"], [1, 0.7, 0.9, 1.1]))).toBe(2);
  });

  it("does not shade without a loss problem in the verdict", () => {
    expect(lossShadeFrom(detail(["Gradient spikes from epoch 2, 5 times"], [1, 0.8, 1.5, 2]))).toBeNull();
    expect(lossShadeFrom(detail([], [1, 0.8, 1.5, 2]))).toBeNull();
  });

  it("does not shade when the data do not back the epoch (unknown epoch, or the loss ends lower)", () => {
    expect(lossShadeFrom(detail(["Validation loss rose from epoch 9"], [1, 0.8, 0.9]))).toBeNull();
    expect(lossShadeFrom(detail(["Validation loss rose from epoch 2"], [1, 0.9, 0.8, 0.7]))).toBeNull();
    expect(lossShadeFrom(detail(["Validation loss rose from epoch 3"], [1, 0.9, 0.8]))).toBeNull(); // nothing after it
  });

  it("does not shade a loss problem with no epoch in it", () => {
    expect(lossShadeFrom(detail(["Validation loss diverged"], [1, 0.8, 1.5, 2]))).toBeNull();
  });
});

describe("log colour scale labels", () => {
  it("labels the ends with the real values, not the decade", () => {
    // Swin rel_update, 1.38 to 1.61: both ends used to read "1e0".
    const ticks = scaleTicks(Math.log10(1.38), Math.log10(1.61), { log: true });
    expect(ticks.map((t) => t.label)).toEqual(["1.4", "1.6"]);
    expect(ticks.map((t) => t.frac)).toEqual([0, 1]);
  });
  it("keeps the powers of ten in between, away from the ends", () => {
    const labels = scaleTicks(-5.2, -1.1, { log: true }).map((t) => t.label);
    expect(labels[0]).toBe("6.3e-6");
    expect(labels).toContain("1e-4");
    expect(labels[labels.length - 1]).toBe("0.079");
  });
  it("tells two ends apart when they round alike", () => {
    const [lo, hi] = scaleTicks(Math.log10(1.401), Math.log10(1.449), { log: true });
    expect(lo?.label).not.toBe(hi?.label);
  });
  it("formats values short", () => {
    expect(fmtValue(0.00001234)).toBe("1.2e-5");
    expect(fmtValue(407)).toBe("410");
  });
});

describe("layer x time heatmap tooltip", () => {
  it("names the epoch a capture belongs to, never the next one", () => {
    const h = { ...HEATMAP, x: [0.4, 14.9], y: ["a"], z: [[0.1, 0.2]] };
    const opt = heatmapOption(h, LIGHT) as unknown as {
      xAxis: { data: string[] };
      tooltip: { formatter: (p: { data: number[] }) => string };
    };
    expect(opt.xAxis.data).toEqual(["1", "15"]);
    const text = opt.tooltip.formatter({ data: [1, 0, -0.7, 0.2] });
    expect(text).toContain("epoch 15 (90% in)");
    expect(text).not.toContain("16");
  });
});

describe("histograms", () => {
  const set = {
    kind: "weights",
    groups: ["blocks.6"],
    group: "blocks.6",
    epochs: [1],
    ridge_epochs: [1],
    series: [{ epoch: 1, edges: [-1, -0.5, 0, 0.5, 1], counts: [3, 12, 9876, 0] }],
  };
  it("counts on a log axis, so a bin holding 99% of them does not flatten the tails", () => {
    const opt = histogramOption(set, 1, LIGHT) as unknown as {
      yAxis: { type: string };
      series: { data: (number | null)[] }[];
    };
    expect(opt.yAxis.type).toBe("log");
    expect(opt.series[0]?.data).toEqual([3, 12, 9876, null]); // an empty bin has no bar on a log axis
  });
  it("says which epochs the stacked view draws", () => {
    const all = Array.from({ length: 15 }, (_, i) => i + 1);
    expect(shownEpochsNote(all, all)).toContain("every epoch");
    expect(shownEpochsNote(all, all.filter((e) => e !== 8))).toContain("14 of 15 epochs");
  });
});
