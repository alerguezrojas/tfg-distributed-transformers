import { describe, expect, it } from "vitest";
import { compareView, speedupView } from "../test/compareFixtures";
import { DARK, LIGHT } from "./charts";
import { curvesMinusReference, runNames, seriesNames } from "./compare";
import {
  COMPARE_DARK,
  COMPARE_LIGHT,
  compareColors,
  curveRows,
  curvesOption,
  energyOption,
  energyRows,
  energySentence,
  legendOf,
  metricsGrid,
  metricsOption,
  metricsRows,
  perclassOption,
  perclassRows,
  scalingOption,
  speedupBars,
  speedupOption,
  speedupRows,
} from "./compareCharts";

type Series = { id?: string; type: string; name?: string; stack?: string; data: unknown[]; itemStyle?: { color?: string }; areaStyle?: unknown }[];
const series = (o: unknown) => (o as { series: Series }).series;

describe("series colours", () => {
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

  it("has a colour for each of the twelve runs, all different", () => {
    expect(new Set(COMPARE_LIGHT).size).toBe(12);
    expect(new Set(COMPARE_DARK).size).toBe(12);
  });

  it("starts with the four colours of the system", () => {
    expect(COMPARE_LIGHT.slice(0, 4)).toEqual(LIGHT.series);
    expect(COMPARE_DARK.slice(0, 4)).toEqual(DARK.series);
  });

  it.each([
    ["light", COMPARE_LIGHT, LIGHT.surface],
    ["dark", COMPARE_DARK, DARK.surface],
  ])("every colour reaches 3:1 on the surface (%s)", (_n, colors, surface) => {
    for (const c of colors) expect(ratio(c, surface), c).toBeGreaterThanOrEqual(3);
  });

  it("follows the theme", () => {
    expect(compareColors(true)).toBe(COMPARE_DARK);
    expect(compareColors(false)).toBe(COMPARE_LIGHT);
  });

  it("makes a legend without the reference", () => {
    expect(legendOf(["a", "b", "c"], ["#111111", "#222222", "#333333"], 1)).toEqual([
      { name: "a", color: "#111111" },
      { name: "c", color: "#333333" },
    ]);
  });
});

describe("curves", () => {
  const view = compareView();
  const names = seriesNames(view);
  const set = view.curve_sets[0]!;

  it("draws a seed group as a mean with a stacked band and a single run as one line", () => {
    const s = series(curvesOption(set, names, COMPARE_LIGHT, LIGHT));
    expect(s.map((x) => x.id)).toEqual(["band-0-lo", "band-0-hi", "line-0", "line-1"]);
    expect(s[0]!.stack).toBe(s[1]!.stack); // stacked: lower edge, then the width above it
    expect(s[0]!.data[0]).toEqual([1, 0.49]);
    expect(s[1]!.data[0]).toEqual([1, expect.closeTo(0.02)]);
    expect(s[1]!.areaStyle).toBeDefined();
    expect(s[2]!.name).toBe(names[0]);
    expect(s[2]!.data).toEqual([[1, 0.5], [2, 0.7], [3, 0.8]]);
  });

  it("leaves a missing value out of the line", () => {
    const gap = { ...set, curves: [{ series: 1, epochs: [1, 2], mean: [0.5, null], std: null, n: null }] };
    expect(series(curvesOption(gap, names, COMPARE_LIGHT, LIGHT))[0]!.data).toEqual([[1, 0.5]]);
  });

  it("tooltip lists the lines only, with the spread of a group, best first", () => {
    const o = curvesOption(set, names, COMPARE_LIGHT, LIGHT) as unknown as {
      tooltip: { formatter: (ps: unknown[]) => string };
    };
    const point = (id: string, name: string, v: number) => ({ seriesId: id, seriesName: name, marker: "", value: [2, v] });
    const text = o.tooltip.formatter([point("band-0-lo", "", 0.68), point("line-1", names[1]!, 0.65), point("line-0", names[0]!, 0.7)]);
    expect(text.split("<br/>")).toEqual(["Epoch 2", ` ${names[0]}: <b>0.7000</b> ± 0.0200`, ` ${names[1]}: <b>0.6500</b>`]);
  });

  it("draws differences around a zero line, without the reference", () => {
    const diff = curvesMinusReference(set, 1);
    const s = series(curvesOption(diff, names, COMPARE_LIGHT, LIGHT, true));
    expect(s).toHaveLength(1);
    expect((s[0] as unknown as { markLine: { data: { yAxis: number }[] } }).markLine.data[0]!.yAxis).toBe(0);
  });

  it("gives the table twin: an epoch per row, mean and spread for a group", () => {
    const t = curveRows(set, names);
    expect(t.header).toEqual(["Epoch", ...names]);
    expect(t.rows[0]).toEqual(["1", "0.5000 ± 0.0100", "0.5500"]);
    expect(t.rows).toHaveLength(3);
  });
});

describe("metrics at the best epoch", () => {
  const view = compareView();
  const names = seriesNames(view);

  it("has the best of each row, and differences against a reference without any best", () => {
    const grid = metricsGrid(view, names, null);
    expect(grid.rows.map((r) => r.best)).toEqual([0, 1]);
    const diff = metricsGrid(view, names, 1);
    expect(diff.rows[0]!.values).toEqual([expect.closeTo(0.02), 0]);
    expect(diff.rows.every((r) => r.best === null)).toBe(true);
    expect(metricsRows(diff, true).rows[0]).toEqual(["QWK", "+0.020", "+0.000"]);
    expect(metricsRows(grid, false).rows[1]).toEqual(["F1", "0.610", "0.640"]);
  });

  it("draws a dot per series on each metric row", () => {
    const grid = metricsGrid(view, names, null);
    const s = series(metricsOption(grid, COMPARE_LIGHT, LIGHT, false));
    expect(s.map((x) => x.type)).toEqual(["scatter", "scatter"]);
    expect(s[0]!.data).toEqual([[0.826, "QWK"], [0.61, "F1"]]);
  });
});

describe("energy, speedup and classes", () => {
  const view = compareView();
  const runs = runNames(view);

  it("stacks training and evaluation energy per run that measured it", () => {
    const s = series(energyOption(view, runs, LIGHT));
    expect(s.map((x) => x.name)).toEqual(["Train", "Eval"]);
    expect(s[0]!.data).toEqual([100, 40]);
    expect(energyRows(view, runs).rows[0]).toEqual([runs[0], "100.0", "20.0", "120.0"]);
  });

  it("says which run used the least energy", () => {
    expect(energySentence(view, runs)).toBe(`Lowest energy: ${runs[2]} (50.0 Wh), 2.4x less than ${runs[0]} (120.0 Wh).`);
    expect(energySentence({ ...view, energy: view.energy.slice(0, 1) }, runs)).toBeNull();
  });

  it("orders the speedup fastest first and colours faster, slower and equal apart", () => {
    const sv = speedupView();
    const bars = speedupBars(sv, view, runs);
    expect(bars.map((b) => b.run_id)).toEqual(["r1", "r3"]);
    expect(speedupRows(bars).rows[0]).toEqual([runs[0], "6.00", "1.67x", "different model, not directly comparable, 83% of ideal 2x"]);
    expect(speedupRows(bars).rows[1]![2]).toBe("baseline");
    const colours = (series(speedupOption(bars, LIGHT))[0]!.data as { itemStyle: { color: string } }[]).map((d) => d.itemStyle.color);
    expect(colours).toEqual([LIGHT.diverging[1], LIGHT.train]);
    const slower = speedupBars(speedupView({ rows: [{ ...sv.rows[1]!, speedup: 0.5 }] }), view, runs);
    expect((series(speedupOption(slower, LIGHT))[0]!.data as { itemStyle: { color: string } }[])[0]!.itemStyle.color).toBe(LIGHT.diverging[5]);
  });

  it("draws the perfect-scaling line and one point per distributed run", () => {
    const s = series(scalingOption(speedupView(), view, runs, COMPARE_LIGHT, LIGHT));
    expect(s.map((x) => x.type)).toEqual(["line", "scatter"]);
    expect(s[0]!.data).toEqual([["1", 10], ["2", 5], ["4", 2.5], ["8", 1.25]]);
    expect(s[1]!.data).toEqual([["2", 6]]);
  });

  it("draws the F1 of each class and run, and leaves a missing run out", () => {
    const o = perclassOption(view, runs, LIGHT);
    expect((series(o)[0]!.data as number[][]).length).toBe(6);
    expect(perclassRows(view, runs)).toEqual({
      header: ["Class", runs[0], runs[2]],
      rows: [["ISUP 0", "0.900", "0.850"], ["ISUP 1", "0.600", "0.500"], ["ISUP 2", "0.000", "0.000"]],
    });
  });
});
