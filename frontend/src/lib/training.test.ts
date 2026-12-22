import { withGaps } from "./trainingCharts";
import { describe, expect, it, vi } from "vitest";
import { NO_SYSTEM, runDetail, runLog, trainingView } from "../test/fixtures";
import { LIGHT, legendRows } from "./charts";
import { filterLines, linesText, logSummary, splitMatches } from "./log";
import { liveInterval, liveText } from "./live";
import { saveText, slug, toCsv } from "./download";
import {
  availability,
  chosenView,
  fmtClock,
  gpuHas,
  gpuTable,
  lossTable,
  metricSeries,
  metricsTable,
  orderedViews,
  pickColumns,
  testLabel,
} from "./training";
import { filterSettings } from "./details";
import { lrCurve, metricCurves, lossCurves } from "./trainingCharts";

describe("views of the Training tab", () => {
  it("puts the views with data first, each group in its own order", () => {
    expect(orderedViews({ curves: true, replay: true, pace: true, system: true })).toEqual(["curves", "replay", "pace", "system"]);
    expect(orderedViews({ curves: true, replay: true, pace: false, system: true })).toEqual(["curves", "replay", "system", "pace"]);
    expect(orderedViews({ curves: false, replay: false, pace: false, system: true })).toEqual(["system", "curves", "replay", "pace"]);
  });

  it("reads availability from the server's answer", () => {
    const t = trainingView({ system: NO_SYSTEM });
    expect(availability(t)).toEqual({ curves: true, replay: true, pace: true, system: false });
  });

  it("chooses the wanted view, else the first one with data", () => {
    const order = orderedViews({ curves: false, replay: false, pace: true, system: false });
    expect(chosenView("system", order)).toBe("system"); // an empty view can be chosen
    expect(chosenView("nope", order)).toBe("pace");
    expect(chosenView(null, order)).toBe("pace");
  });
});

describe("curves", () => {
  const d = runDetail();

  it("puts the main validation metric first and flags it", () => {
    const series = metricSeries(d);
    expect(series.map((s) => [s.label, s.main])).toEqual([["AUC", true], ["Accuracy", false]]);
    // QWK in a run without ordered classes: its column exists and is empty.
    const empty = { ...d.val_metrics[0]!, key: "val_qwk", label: "QWK", values: d.curves.map(() => null) };
    expect(metricSeries({ ...d, val_metrics: [...d.val_metrics, empty] })).toEqual(series);
    expect(metricSeries({ ...d, val_metrics: [] })).toEqual([{ label: "AUC", values: [0.6, 0.8, 0.915], main: true }]);
    expect(metricSeries({ ...d, val_metrics: [], curves: d.curves.map((c) => ({ ...c, val_metric: null })) })).toEqual([]);
  });

  it("builds the tables behind the charts, with a dash for what is missing", () => {
    expect(lossTable(d).rows[0]).toEqual(["1", "1.0000", "1.1000"]);
    const t = metricsTable({ ...d, val_metrics: [{ ...d.val_metrics[0]!, values: [0.6, null, 0.9] }] });
    expect(t.header).toEqual(["Epoch", "Validation AUC"]);
    expect(t.rows[1]).toEqual(["2", "-"]);
  });

  it("marks the best epoch in the loss chart and the test value in the metrics chart", () => {
    const loss = lossCurves(d, LIGHT) as { series: { markLine?: { data: unknown[] } }[] };
    expect(loss.series[0]?.markLine?.data).toEqual([{ xAxis: 3 }]);

    expect(testLabel(d)).toBeNull();
    const tested = { ...d, run: { ...d.run, test: 0.9 } };
    expect(testLabel(tested)).toBe("Test AUC 0.900");
    const opt = metricCurves(tested, LIGHT) as {
      series: { name: string; markLine: { data: { xAxis?: number; yAxis?: number }[] }; markPoint?: unknown }[];
    };
    expect(opt.series.map((s) => s.name)).toEqual(["AUC", "Accuracy"]);
    expect(opt.series[0]?.markLine.data).toMatchObject([{ xAxis: 3 }, { yAxis: 0.9 }]);
    expect(opt.series[0]?.markPoint).toBeDefined();
    expect(metricCurves(d, LIGHT)).toMatchObject({ series: [{ markLine: { data: [{ xAxis: 3 }] } }, {}] });
  });

  it("dots the series beyond the colours of the system and keeps the main one the accent", () => {
    const many = Array.from({ length: 8 }, (_, i) => ({ key: `val_m${i}`, label: `M${i}`, higher_is_better: true, values: [0.1, 0.2, 0.3] }));
    const opt = metricCurves({ ...d, val_metrics: many, metric_name: "M2" }, LIGHT) as {
      series: { name: string; lineStyle: { color: string; type: unknown } }[];
    };
    expect(opt.series[0]?.name).toBe("M2");
    expect(opt.series[0]?.lineStyle.color).toBe(LIGHT.accent);
    const types = opt.series.slice(1).map((s) => s.lineStyle.type);
    expect(types.filter((t) => t === "solid")).toHaveLength(5);
    expect(types.filter((t) => Array.isArray(t))).toHaveLength(2);
  });

  it("uses a log axis for a learning rate that spans decades", () => {
    const flat = lrCurve([1, 2, 3], [0.001, 0.0009, 0.0008], 2, LIGHT) as { yAxis: { type: string } };
    const decayed = lrCurve([1, 2, 3], [0.001, 0.0001, 0.000001], 2, LIGHT) as { yAxis: { type: string } };
    expect(flat.yAxis.type).toBe("value");
    expect(decayed.yAxis.type).toBe("log");
  });
});

describe("legendRows", () => {
  it("counts the rows by the length of the names", () => {
    expect(legendRows(["AUC", "F1", "Accuracy", "Precision", "Recall"])).toBe(1);
    expect(legendRows(["actinic keratoses and intraepithelial carcinoma (0.948)", "basal cell carcinoma (0.959)"])).toBe(2);
    expect(legendRows([])).toBe(1);
  });
});

describe("system", () => {
  const t = trainingView();

  it("formats a clock", () => {
    expect(fmtClock(0)).toBe("0:00");
    expect(fmtClock(185)).toBe("3:05");
    expect(fmtClock(3723)).toBe("1:02:03");
  });

  it("joins the GPUs on the union of their sample times", () => {
    const a = t.system.gpus[0]!;
    const b = { ...a, index: 1, t_s: [0, 3], util_pct: [50, 60], mem_used_mb: [1, 2], power_w: [1, 2], temp_c: [1, 2] };
    const table = gpuTable([a, b], "util_pct", "%");
    expect(table.header).toEqual(["Seconds since start", "GPU 0 (%)", "GPU 1 (%)"]);
    expect(table.rows).toEqual([["0", "10.0", "50.0"], ["2", "20.0", "-"], ["3", "-", "60.0"], ["4", "30.0", "-"]]);
    expect(gpuTable([a], "util_pct", "%").header[1]).toBe("GPU (%)");
  });

  it("does not offer a chart of a field the GPUs never reported", () => {
    const gpus = [{ ...t.system.gpus[0]!, temp_c: [null, null, null] }];
    expect(gpuHas(gpus, "temp_c")).toBe(false);
    expect(gpuHas(gpus, "util_pct")).toBe(true);
  });
});

describe("CSV and tables", () => {
  it("writes RFC 4180 CSV, quoting commas, quotes and line breaks", () => {
    const csv = toCsv({ header: ["a", "b,c"], rows: [["1", 'say "hi"'], ["2", "x\ny"]] });
    expect(csv).toBe('a,"b,c"\r\n1,"say ""hi"""\r\n2,"x\ny"\r\n');
  });

  it("picks columns and names files", () => {
    expect(pickColumns({ header: ["E", "A", "B"], rows: [["1", "a", "b"]] }, [0, 2])).toEqual({ header: ["E", "B"], rows: [["1", "b"]] });
    expect(slug("Samples per second, by epoch")).toBe("samples-per-second-by-epoch");
  });

  it("saves a file built in the browser", () => {
    const urls: Blob[] = [];
    const orig = { create: URL.createObjectURL, revoke: URL.revokeObjectURL };
    URL.createObjectURL = (b: Blob | MediaSource) => (urls.push(b as Blob), "blob:x");
    URL.revokeObjectURL = () => undefined;
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    try {
      saveText("t.csv", "a,b\r\n", "text/csv");
    } finally {
      URL.createObjectURL = orig.create;
      URL.revokeObjectURL = orig.revoke;
      click.mockRestore();
    }
    expect(urls).toHaveLength(1);
    expect(urls[0]?.type).toBe("text/csv;charset=utf-8");
  });
});

describe("log", () => {
  const log = runLog({ lines: ["a one", "B two", "c ONE"], first_line: 98, total_lines: 100, truncated: true });

  it("keeps the lines that match, case-insensitively, with their real line numbers", () => {
    expect(filterLines(log, "one")).toEqual([{ n: 98, text: "a one" }, { n: 100, text: "c ONE" }]);
    expect(filterLines(log, "  ")).toHaveLength(3);
    expect(filterLines(log, "zzz")).toEqual([]);
  });

  it("cuts a line into matching and non-matching pieces", () => {
    expect(splitMatches("one two ONE", "one")).toEqual([
      { text: "one", hit: true },
      { text: " two ", hit: false },
      { text: "ONE", hit: true },
    ]);
    expect(splitMatches("nothing", "x")).toEqual([{ text: "nothing", hit: false }]);
    expect(splitMatches("abc", "")).toEqual([{ text: "abc", hit: false }]);
  });

  it("says which part of the log is on screen", () => {
    expect(logSummary(log, 3, "")).toBe("last 3 of 100 lines");
    expect(logSummary(log, 2, "one")).toBe("2 of last 3 of 100 lines match");
    expect(logSummary(runLog(), 4, "")).toBe("4 lines");
    expect(linesText([{ n: 1, text: "x" }, { n: 2, text: "y" }])).toBe("x\ny\n");
  });

  it("filters the settings by name or value", () => {
    const s = [{ name: "training.lr", value: "0.0001" }, { name: "model.name", value: "vit_tiny" }];
    expect(filterSettings(s, "VIT")).toEqual([s[1]]);
    expect(filterSettings(s, "training")).toEqual([s[0]]);
    expect(filterSettings(s, "")).toEqual(s);
  });
});

describe("live refresh", () => {
  it("polls every 5 s only while the run is running", () => {
    expect(liveInterval("running")).toBe(5000);
    for (const state of ["completed", "failed", "stalled", "early_stopped", undefined]) expect(liveInterval(state)).toBe(false);
  });

  it("says where the run is with what it knows", () => {
    expect(liveText(null)).toBe("");
    expect(liveText({ epoch: 4, epochs: 15, batch: 120, n_batches: 310 })).toBe("epoch 4 of 15, batch 120 of 310");
    expect(liveText({ epoch: 4, epochs: 15, batch: null, n_batches: null })).toBe("epoch 4 of 15");
    expect(liveText({ epoch: 1, epochs: null, batch: 3, n_batches: null })).toBe("epoch 1, batch 3");
    expect(liveText({ epoch: null, epochs: 15, batch: null, n_batches: null })).toBe("");
  });
});

describe("withGaps", () => {
  it("cuts the line where the sampler stopped, and keeps a lone sample as a dot", () => {
    const pts = withGaps([0, 5, 10, 90, 170, 175, 180, 185, 190], [1, 1, 1, 2, 3, 3, 3, 3, 3]);
    expect(pts.slice(2, 7)).toEqual([[10, 1], [50, null], { value: [90, 2], symbol: "circle", symbolSize: 4 }, [130, null], [170, 3]]);
    expect(pts).toHaveLength(11);
  });

  it("leaves an even series and the missing values as they were", () => {
    expect(withGaps([0, 5, 10], [1, null, 3])).toEqual([[0, 1], [10, 3]]);
    expect(withGaps([0], [1])).toEqual([[0, 1]]);
    expect(withGaps([], [])).toEqual([]);
  });
});
