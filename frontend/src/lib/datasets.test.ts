import { afterEach, describe, expect, it } from "vitest";
import { setCurrentLang } from "../i18n";
import { pandaView } from "../test/datasetFixtures";
import { LIGHT } from "./charts";
import {
  chartHeight,
  classOrder,
  compareDatasetHref,
  datasetHref,
  distributionOption,
  distributionRows,
  exampleUrl,
  fmtShare,
  pickSplit,
  runsOfDatasetHref,
  share,
  sizeItems,
  sizeLine,
  taskKey,
} from "./datasets";

afterEach(() => setCurrentLang("en"));

describe("links", () => {
  it("point at the dataset, its runs, Compare and its pictures", () => {
    expect(datasetHref("medmnist_derma")).toBe("/datasets/medmnist_derma");
    expect(runsOfDatasetHref("panda")).toBe("/runs?dataset=panda");
    expect(compareDatasetHref("panda")).toBe("/compare?dataset=panda");
    expect(exampleUrl("panda", 3)).toBe("/api/datasets/panda/classes/3/image");
  });

  it("encode a name that is not plain", () => {
    expect(datasetHref("a/b")).toBe("/datasets/a%2Fb");
    expect(exampleUrl("a b", 0)).toBe("/api/datasets/a%20b/classes/0/image");
  });
});

describe("splits and sizes", () => {
  const d = pandaView().distribution;

  it("take the split asked for, or the first one there is", () => {
    expect(pickSplit(d, "val")?.split).toBe("val");
    expect(pickSplit(d, "test")?.split).toBe("train");
    expect(pickSplit(d, null)?.split).toBe("train");
    expect(pickSplit({ ...d, splits: [] }, "train")).toBeUndefined();
  });

  it("list only the splits that exist, in order", () => {
    expect(sizeItems({ train: null, val: null, test: 155 })).toEqual([{ split: "test", n: 155 }]);
    expect(sizeLine({ train: 7433, val: 1593, test: 1590 })).toBe("7,433 training, 1,593 validation, 1,590 test");
    expect(sizeLine({})).toBe("");
  });

  it("name the task", () => {
    expect(taskKey("multilabel", false)).toBe("ds.task.multilabel");
    expect(taskKey("binary", false)).toBe("ds.task.binary");
    expect(taskKey("multiclass", true)).toBe("ds.task.ordinal");
    expect(taskKey("multiclass", false)).toBe("ds.task.multiclass");
  });
});

describe("the class chart", () => {
  const view = pandaView();
  const train = view.distribution.splits[0]!;

  it("keeps ordered classes in their order and sorts the others by size", () => {
    expect(classOrder([3, 9, 5], false)).toEqual([1, 2, 0]);
    expect(classOrder([3, 9, 5], true)).toEqual([0, 1, 2]);
    expect(classOrder([4, 4, 4], false)).toEqual([0, 1, 2]);
  });

  it("draws one bar per class with its count, the first at the top", () => {
    const o = distributionOption(view.distribution, train, true, LIGHT) as { series: { data: number[] }[]; yAxis: { data: string[]; inverse: boolean } };
    expect(o.yAxis.data).toEqual(["ISUP 0", "ISUP 1", "ISUP 2", "ISUP 3", "ISUP 4", "ISUP 5"]);
    expect(o.yAxis.inverse).toBe(true);
    expect(o.series[0]!.data).toEqual([2025, 1866, 940, 870, 875, 857]);
  });

  it("orders a non-ordinal dataset by size", () => {
    const d = { ...view.distribution, classes: ["a", "b", "c"] };
    const s = { ...train, counts: [1, 30, 7] };
    const o = distributionOption(d, s, false, LIGHT) as { yAxis: { data: string[] } };
    expect(o.yAxis.data).toEqual(["b", "c", "a"]);
  });

  it("has a table twin with the share of the split, and a dash when the size is unknown", () => {
    const rows = distributionRows(view.distribution, train, true);
    expect(rows.header).toEqual(["Class", "Samples", "Share of the split"]);
    expect(rows.rows[0]).toEqual(["ISUP 0", "2025", "27%"]);
    const unknown = distributionRows(view.distribution, { ...train, n: null }, true);
    expect(unknown.rows[0]).toEqual(["ISUP 0", "2025", "-"]);
  });

  it("gives every class room", () => {
    expect(chartHeight(1)).toBe(200);
    expect(chartHeight(19)).toBeGreaterThan(chartHeight(6));
  });

  it("writes the share with the space of Spanish", () => {
    expect(share(1, 4)).toBe(0.25);
    expect(share(1, null)).toBeNull();
    expect(share(1, 0)).toBeNull();
    expect(fmtShare(0.25)).toBe("25%");
    expect(fmtShare(0.025)).toBe("2.5%");
    setCurrentLang("es");
    expect(fmtShare(0.25)).toBe("25 %");
  });
});
