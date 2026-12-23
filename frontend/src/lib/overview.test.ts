import { describe, expect, it } from "vitest";
import type { ClassReport, RunDetail } from "./api";
import { fmtDelta, fmtPercent, fmtPoints, kpiBand } from "./overview";
import { runDetail } from "../test/fixtures";
import {
  errorSpread,
  fmtRecall,
  lowestRecall,
  nearbySentence,
  recallSentence,
  rowLabel,
  shadePercent,
  topMistake,
} from "./classes";

const report = (over: Partial<ClassReport> = {}): ClassReport => ({
  available: true,
  epoch: 3,
  epochs: [1, 2, 3],
  classes: ["ISUP 0", "ISUP 1", "ISUP 2", "ISUP 3"],
  ordinal: true,
  confusion: [
    [8, 2, 0, 0],
    [1, 6, 3, 0],
    [0, 4, 4, 2],
    [1, 0, 0, 9],
  ],
  support: [10, 10, 10, 10],
  recall: [0.8, 0.6, 0.4, 0.9],
  exact: 0.675,
  within_one: 0.975,
  first: { epoch: 1, exact: 0.525, within_one: 0.8 },
  ...over,
});

/** The fixture run is an AUC run: metric 0.6 -> 0.915 (best epoch 3) and an Accuracy series. */
function auc(): RunDetail {
  return runDetail();
}

describe("formats", () => {
  it("signs the change of a metric with three decimals", () => {
    expect(fmtDelta(0.132)).toBe("+0.132");
    expect(fmtDelta(-0.02)).toBe("-0.020");
    expect(fmtDelta(0)).toBe("+0.000");
  });
  it("writes shares with one decimal and their change in points", () => {
    expect(fmtPercent(0.9033)).toBe("90.3%");
    expect(fmtPoints(0.151)).toBe("+15.1 pts");
    expect(fmtPoints(-0.02)).toBe("-2.0 pts");
  });
});

describe("kpiBand", () => {
  it("gives the main metric and Accuracy of a non-ordinal task, with the change since epoch 1", () => {
    const k = kpiBand(auc(), null);
    expect(k.map((x) => x.label)).toEqual(["Validation AUC", "Accuracy"]);
    expect(k[0]?.value).toBe("0.915");
    expect(k[0]?.delta).toEqual({ text: "+0.315", reference: "since epoch 1 (0.600)", good: true });
    expect(k[1]?.delta?.text).toBe("+0.250");
  });

  it("does not repeat the AUC when it is the main metric, and adds it when it is not", () => {
    const d = auc();
    expect(kpiBand(d, null).some((x) => x.label === "AUC")).toBe(false);
    const f1: RunDetail = {
      ...d,
      metric_name: "F1",
      val_metrics: [{ key: "val_f1", label: "F1", higher_is_better: true, values: [0.5, 0.7] }, ...d.val_metrics],
    };
    expect(kpiBand(f1, null).map((x) => x.label)).toEqual(["Validation F1", "Accuracy", "AUC"]);
  });

  it("swaps Accuracy for within-one and exact in the ordered classes", () => {
    const d: RunDetail = { ...auc(), metric_name: "QWK", val_metrics: [] };
    const k = kpiBand(d, report());
    expect(k.map((x) => x.label)).toEqual(["Validation QWK", "Within one grade", "Exact grade"]);
    expect(k[1]?.value).toBe("97.5%");
    expect(k[1]?.delta).toEqual({ text: "+17.5 pts", reference: "since epoch 1 (80.0%)", good: true });
    expect(k[2]?.delta?.text).toBe("+15.0 pts");
  });

  it("names the epoch of the report when it is not the best one", () => {
    const d: RunDetail = { ...auc(), metric_name: "QWK", val_metrics: [] };
    const k = kpiBand(d, report({ epoch: 1 }));
    expect(k[1]?.label).toBe("Within one grade, epoch 1");
    expect(k[1]?.delta).toBeUndefined();
  });

  it("marks a worse figure and leaves out the change with a single epoch", () => {
    const worse = { ...auc(), curves: [{ epoch: 1, val_metric: 0.9 }, { epoch: 3, val_metric: 0.8 }] } as RunDetail;
    expect(kpiBand(worse, null)[0]?.delta?.good).toBe(false);
    const one = { ...auc(), curves: [{ epoch: 3, val_metric: 0.8 }] } as RunDetail;
    const k = kpiBand(one, null)[0];
    expect(k?.delta).toBeUndefined();
    expect(k?.note).toBe("at epoch 3");
  });

  it("is only the main metric when the run has no epoch table, and nothing without a best epoch", () => {
    expect(kpiBand({ ...auc(), val_metrics: [] }, null)).toHaveLength(1);
    expect(kpiBand({ ...auc(), curves: [] }, null)).toEqual([]);
  });

  it("ignores a report that is not available", () => {
    const k = kpiBand(auc(), report({ available: false }));
    expect(k.map((x) => x.label)).toEqual(["Validation AUC", "Accuracy"]);
  });
});

describe("kpiBand with few metrics", () => {
  const s = (key: string, label: string, values: number[]) => ({ key, label, higher_is_better: true, values });
  it("fills the band up to four with the rest of the table, never repeating the main metric", () => {
    const d: RunDetail = {
      ...auc(),
      metric_name: "F1",
      val_metrics: [
        s("val_f1", "F1", [0.4, 0.6, 0.7]),
        s("val_acc", "Accuracy", [0.8, 0.85, 0.9]),
        s("val_prec", "Precision", [0.3, 0.4, 0.5]),
        s("val_rec", "Recall", [0.2, 0.3, 0.4]),
        s("val_auc", "AUC", [0.6, 0.7, 0.8]),
      ],
    };
    expect(kpiBand(d, null).map((k) => k.label)).toEqual(["Validation F1", "Accuracy", "AUC", "Precision"]);
  });
  it("leaves out Accuracy in a multi-label run, where the negatives inflate it", () => {
    const d: RunDetail = {
      ...auc(),
      metric_name: "F1",
      settings: [{ name: "Task", value: "multilabel" }],
      val_metrics: [
        s("val_f1", "F1", [0.4, 0.6, 0.7]),
        s("val_acc", "Accuracy", [0.8, 0.85, 0.9]),
        s("val_prec", "Precision", [0.3, 0.4, 0.5]),
        s("val_auc", "AUC", [0.6, 0.7, 0.8]),
      ],
    };
    expect(kpiBand(d, null).map((k) => k.label)).toEqual(["Validation F1", "AUC", "Precision"]);
  });
  it("leaves the band short when the table has nothing else", () => {
    expect(kpiBand({ ...auc(), val_metrics: [] }, null)).toHaveLength(1);
  });
});

describe("class text", () => {
  it("counts the mistakes next to the right class", () => {
    expect(errorSpread(report().confusion)).toEqual({ errors: 13, nearby: 12 });
    expect(nearbySentence(report())).toBe("92% of the mistakes are one grade off.");
  });
  it("says nothing without ordered classes or without mistakes", () => {
    expect(nearbySentence(report({ ordinal: false }))).toBeNull();
    expect(nearbySentence({ ordinal: true, confusion: [[3, 0], [0, 4]] })).toBeNull();
  });
  it("names the two lowest recalls, lowest first, ignoring classes without samples", () => {
    expect(lowestRecall(report())).toEqual([
      { name: "ISUP 2", recall: 0.4 },
      { name: "ISUP 1", recall: 0.6 },
    ]);
    expect(recallSentence(report())).toBe("ISUP 2 (0.40) and ISUP 1 (0.60) have the lowest recall.");
    const sparse = report({ support: [10, 0, 10, 10], recall: [0.8, null, 0.4, 0.9] });
    expect(lowestRecall(sparse).map((c) => c.name)).toEqual(["ISUP 2", "ISUP 0"]);
  });
  it("names one class when there are fewer than four", () => {
    const small = { classes: ["a", "b"], recall: [0.9, 0.5], support: [3, 3] };
    expect(recallSentence(small)).toBe("b (0.50) has the lowest recall.");
    expect(recallSentence({ classes: [], recall: [], support: [] })).toBeNull();
  });
  it("formats a recall", () => {
    expect(fmtRecall(0.8525)).toBe("0.85");
    expect(fmtRecall(null)).toBe("-");
  });
});

describe("matrix cells", () => {
  it("shades by the share of the row, saturating at 90%", () => {
    expect(shadePercent(0)).toBe(0);
    expect(shadePercent(0.9)).toBe(85);
    expect(shadePercent(1)).toBe(85);
  });
  it("finds the most common mistake of a class, the first one on a tie", () => {
    expect(topMistake([1, 6, 3, 0], 1)).toEqual({ to: 2, n: 3, errors: 4 });
    expect(topMistake([2, 8, 2], 1)).toEqual({ to: 0, n: 2, errors: 4 });
    expect(topMistake([0, 9], 1)).toBeNull();
  });
  it("words the row label", () => {
    expect(rowLabel(["ISUP 0"], 0)).toBe("ISUP 0");
    expect(rowLabel(["basal cell carcinoma", "x"], 0)).toBe("0. basal cell carcinoma");
  });
});
