import { describe, expect, it } from "vitest";
import {
  bootCost,
  bracketText,
  cellSentence,
  cellText,
  cellTitle,
  chosenView,
  compactCount,
  confusionTable,
  countsTable,
  defaultBoot,
  defaultThreshold,
  epochLabel,
  firstClasses,
  intParam,
  intervalText,
  orderedViews,
  pageCount,
  rowTotals,
  sortClasses,
  thresholdParam,
  weakestClasses,
  withSign2,
} from "./errors";
import type { ConfusionResult, ErrorView } from "./errorsApi";

const view = (key: string, available: boolean): ErrorView => ({ key, label: key, available, needs: "needs data" });

describe("views", () => {
  const all = [view("samples", true), view("subgroups", false), view("confusion", true), view("curves", false), view("per-class", true)];

  it("puts the views with data first, each group in the fixed order", () => {
    expect(orderedViews(all).map((v) => v.key)).toEqual(["confusion", "per-class", "samples", "curves", "subgroups"]);
  });

  it("ignores views the page does not know", () => {
    expect(orderedViews([view("mystery", true), view("confusion", true)]).map((v) => v.key)).toEqual(["confusion"]);
  });

  it("opens the wanted view, else the first with data", () => {
    const order = orderedViews(all);
    expect(chosenView("curves", order)?.key).toBe("curves");
    expect(chosenView("nope", order)?.key).toBe("confusion");
    expect(chosenView(null, order)?.key).toBe("confusion");
    expect(chosenView(null, [])).toBeUndefined();
  });
});

describe("URL parameters", () => {
  it("reads whole epochs only", () => {
    expect(intParam("14")).toBe(14);
    expect(intParam("0")).toBe(0);
    expect(intParam("1.5")).toBeNull();
    expect(intParam("-2")).toBeNull();
    expect(intParam("abc")).toBeNull();
    expect(intParam(null)).toBeNull();
  });

  it("reads a threshold strictly between 0 and 1", () => {
    expect(thresholdParam("0.25")).toBe(0.25);
    expect(thresholdParam("0")).toBeNull();
    expect(thresholdParam("1")).toBeNull();
    expect(thresholdParam("x")).toBeNull();
    expect(thresholdParam(null)).toBeNull();
  });

  it("starts the threshold at the recorded one, rounded and kept in 0.05-0.95", () => {
    expect(defaultThreshold(0.2)).toBe(0.2);
    expect(defaultThreshold(0.2449)).toBe(0.24);
    expect(defaultThreshold(0.01)).toBe(0.05);
    expect(defaultThreshold(0.99)).toBe(0.95);
    expect(defaultThreshold(null)).toBe(0.5);
  });

  it("names the best epoch", () => {
    expect(epochLabel(14, 14)).toBe("Epoch 14, the best");
    expect(epochLabel(3, 14)).toBe("Epoch 3");
    expect(epochLabel(3, null)).toBe("Epoch 3");
  });
});

describe("numbers", () => {
  it("shortens big counts for the cells", () => {
    expect(compactCount(999)).toBe("999");
    expect(compactCount(9999)).toBe("9999");
    expect(compactCount(43_884)).toBe("43.9k");
    expect(compactCount(250_000)).toBe("250k");
    expect(compactCount(1_500_000)).toBe("1.5M");
  });

  it("writes intervals and leaves undefined values as a dash", () => {
    expect(intervalText({ estimate: 0.9123, lo: 0.8871, hi: 0.9346 })).toBe("0.912 [0.887, 0.935]");
    expect(intervalText({ estimate: 0.5, lo: null, hi: null })).toBe("0.500");
    expect(intervalText({ estimate: null, lo: null, hi: null })).toBe("-");
    expect(intervalText(null)).toBe("-");
    expect(bracketText({ estimate: 0.5, lo: 0.4, hi: 0.6 })).toBe("[0.400, 0.600]");
    expect(bracketText({ estimate: 0.5, lo: null, hi: null })).toBeNull();
  });

  it("signs the intercept", () => {
    expect(withSign2(0.123)).toBe("+0.12");
    expect(withSign2(-0.123)).toBe("-0.12");
    expect(withSign2(0)).toBe("0.00");
  });

  it("turns the bootstrap off for large data and warns about its cost", () => {
    expect(defaultBoot(1500, 19)).toBe(200);
    expect(defaultBoot(119_825, 19)).toBe(0);
    expect(bootCost(1500, 19, 200)).toBeNull();
    expect(bootCost(119_825, 19, 0)).toBeNull();
    expect(bootCost(119_825, 19, 200)).toMatch(/about \d+ seconds/);
  });

  it("counts pages", () => {
    expect(pageCount(0, 24)).toBe(1);
    expect(pageCount(24, 24)).toBe(1);
    expect(pageCount(25, 24)).toBe(2);
  });
});

describe("confusion", () => {
  const multi = {
    kind: "multiclass",
    classes: ["A", "B"],
    matrix: [
      [8, 2],
      [1, 9],
    ],
    per_class: [
      { name: "A", tp: 8, fp: 1, fn: 2, tn: 9 },
      { name: "B", tp: 9, fp: 2, fn: 1, tn: 8 },
    ],
  } as unknown as ConfusionResult;
  const label = { ...multi, kind: "multilabel" } as ConfusionResult;

  it("totals the rows of a multiclass matrix", () => {
    expect(rowTotals(multi)).toEqual([10, 10]);
  });

  it("totals the positives of each class in a multilabel one", () => {
    expect(rowTotals(label)).toEqual([10, 10]);
  });

  it("writes a cell as a count or as a share of its row", () => {
    expect(cellText("counts", 43_884, 100_000)).toBe("43.9k");
    expect(cellText("share", 17, 85)).toBe("20%");
    expect(cellText("share", 1, 1000)).toBe("<1%");
    expect(cellText("share", 0, 10)).toBe("0");
    expect(cellText("share", 3, 0)).toBe("<1%");
  });

  it("says what a cell is", () => {
    expect(cellTitle(multi, 0, 1, 2, 10)).toBe("True A, predicted B: 2 of 10 (20.0%)");
    expect(cellTitle(label, 0, 1, 2, 10)).toBe("Labelled A, predicted B: 2 of 10 (20.0%)");
    expect(cellSentence(multi, 0, 0, 8, 8)).toBe("A: right answers, 8 samples");
    expect(cellSentence(multi, 0, 1, 1, 1)).toBe("A predicted as B, 1 sample");
    expect(cellSentence(multi, 0, 1, 50, 24)).toBe("A predicted as B, 50 samples (showing 24)");
    expect(cellSentence(label, 0, 1, 2, 2)).toBe("Labelled A, also predicted B, 2 samples");
  });

  it("gives the matrix and the counts as tables", () => {
    expect(confusionTable(multi)).toEqual({ header: ["True \\ predicted", "A", "B"], rows: [["A", "8", "2"], ["B", "1", "9"]] });
    expect(countsTable(multi).rows[0]).toEqual(["A", "8", "1", "2", "9"]);
  });
});

describe("per class", () => {
  const rows = [
    { name: "b", support: 5, f1: 0.9 },
    { name: "a", support: 20, f1: 0.4 },
    { name: "c", support: 1, f1: null },
  ];

  it("sorts weakest first with undefined scores last", () => {
    expect(sortClasses(rows, "weakest").map((r) => r.name)).toEqual(["a", "b", "c"]);
    expect(sortClasses(rows, "name").map((r) => r.name)).toEqual(["a", "b", "c"]);
    expect(sortClasses(rows, "support").map((r) => r.name)).toEqual(["a", "b", "c"]);
  });

  it("does not reorder the input", () => {
    sortClasses(rows, "weakest");
    expect(rows.map((r) => r.name)).toEqual(["b", "a", "c"]);
  });

  it("picks the weakest classes in the order of the data", () => {
    expect(weakestClasses(rows, 2)).toEqual(["b", "a"]);
    expect(firstClasses(["x", "y", "z"], 2)).toEqual(["x", "y"]);
  });
});
