import { describe, expect, it } from "vitest";
import { compareView } from "../test/compareFixtures";
import { runRow } from "../test/fixtures";
import {
  EMPTY_STATE,
  cellText,
  compareHref,
  compareSearch,
  curvesMinusReference,
  defaultDataset,
  defaultRuns,
  distinctNames,
  fillTemplate,
  matchesQuery,
  minusReference,
  parseCompare,
  referenceIndex,
  runChoiceLabel,
  runNames,
  seriesNames,
  statusTone,
  tableData,
  toCsv,
  visibleColumns,
} from "./compare";

describe("the selection in the URL", () => {
  it("reads dataset, runs, reference, aggregation and baseline", () => {
    const s = parseCompare(new URLSearchParams("dataset=panda&runs=a,b,a,%20c&ref=b&agg=0&base=c"));
    expect(s).toEqual({ dataset: "panda", runs: ["a", "b", "c"], ref: "b", aggregate: false, baseline: "c" });
  });

  it("tells 'no runs given' (null) from 'an empty selection' ([])", () => {
    expect(parseCompare(new URLSearchParams("")).runs).toBeNull();
    expect(parseCompare(new URLSearchParams("runs=")).runs).toEqual([]);
    expect(parseCompare(new URLSearchParams("agg=1")).aggregate).toBe(true);
    expect(parseCompare(new URLSearchParams("")).aggregate).toBeNull();
  });

  it("keeps at most twelve runs", () => {
    const ids = Array.from({ length: 15 }, (_, i) => `r${i}`).join(",");
    expect(parseCompare(new URLSearchParams(`runs=${ids}`)).runs).toHaveLength(12);
  });

  it("writes a readable link and round-trips, keeping the parameters it does not own", () => {
    const state = { dataset: "panda", runs: ["01122026_100000", "01122026_110000-ab12"], ref: "01122026_100000", aggregate: true, baseline: null };
    const search = compareSearch(state, new URLSearchParams("theme=dark&runs=zzz"));
    expect(search).toBe("?theme=dark&dataset=panda&runs=01122026_100000,01122026_110000-ab12&ref=01122026_100000&agg=1");
    expect(parseCompare(new URLSearchParams(search))).toEqual(state);
    expect(compareSearch(EMPTY_STATE)).toBe("");
  });

  it("links from the Runs page as /compare?runs=a,b", () => {
    expect(compareHref(["a", "b"])).toBe("/compare?runs=a,b");
  });
});

describe("choosing runs", () => {
  const rows = [
    runRow({ id: "a", dataset: "panda", env: "verode", started_at: "2026-11-30T16:00:00" }),
    runRow({ id: "b", dataset: "panda", env: "verode", started_at: "2026-11-30T14:00:00" }),
    runRow({ id: "c", dataset: "panda", env: "kaggle", started_at: "2026-11-30T12:00:00" }),
    runRow({ id: "d", dataset: "panda", env: "verode", started_at: "2026-11-29T12:00:00" }),
    runRow({ id: "e", dataset: "medmnist_breast", env: "local", started_at: "2026-10-17T12:00:00" }),
  ];

  it("starts from the dataset of the newest run", () => {
    expect(defaultDataset(rows)).toBe("panda");
    expect(defaultDataset([])).toBe("");
  });

  it("defaults to the latest session: the newest run's environment and day", () => {
    expect(defaultRuns(rows, "panda")).toEqual(["a", "b"]);
  });

  it("falls back to the two newest runs when the session is a single run", () => {
    expect(defaultRuns(rows, "medmnist_breast")).toEqual(["e"]);
    expect(defaultRuns(rows.slice(2), "panda")).toEqual(["c", "d"]);
  });

  it("leaves out the runs without a finished epoch", () => {
    const empty = runRow({ id: "z", dataset: "panda", started_at: "2026-12-31T10:00:00", epochs_done: 0 });
    expect(defaultRuns([empty, ...rows], "panda")).toEqual(["a", "b"]);
  });

  it("labels and searches a run by its readable name", () => {
    const r = runRow({ title: "vit_base_patch16_224.augreg2_in21k_ft_in1k, ddp, AMP, seed 43 (29 Nov 22:35)", model: "vit_base_patch16_224.augreg2_in21k_ft_in1k", env: "kaggle" });
    expect(runChoiceLabel(r)).toBe("ViT-B/16, ddp, AMP, seed 43");
    expect(matchesQuery(r, "vit ddp 43")).toBe(true);
    expect(matchesQuery(r, "kaggle seed")).toBe(true);
    expect(matchesQuery(r, "resnet")).toBe(false);
  });
});

describe("names", () => {
  const view = compareView();

  it("names the series readably, a seed group with its size", () => {
    expect(seriesNames(view)).toEqual(["ViT-B/16, ddp, AMP, 512 px × 2", "Swin-T, AMP, 512 px"]);
  });

  it("names them for the sentence by what tells them apart, as the Streamlit page does", () => {
    // 'AMP' and '512 px' are shared, so they drop out.
    expect(distinctNames(view)).toEqual(["ViT-B/16, ddp × 2", "Swin-T"]);
  });

  it("adds the date to series that would read the same", () => {
    const twin = { ...view, series: [view.series[1]!, { ...view.series[1]!, started: "30 Nov 08:00" }] };
    expect(seriesNames(twin)).toEqual(["Swin-T, AMP, 512 px (29 Nov 12:00)", "Swin-T, AMP, 512 px (30 Nov 08:00)"]);
  });

  it("keeps the whole name of a series that would be left empty", () => {
    const same = { ...view, series: [view.series[1]!, { ...view.series[1]!, parts: ["AMP"] }] };
    expect(distinctNames(same)).toEqual(["512 px", "Swin-T, AMP"]); // the second one has nothing of its own
  });

  it("names single runs, with the date only for identical ones", () => {
    expect(runNames(view)).toEqual(["ViT-B/16, ddp, AMP, 512 px", "ViT-B/16, ddp, AMP, seed 43, 512 px", "Swin-T, AMP, 512 px"]);
  });

  it("falls back to the dataset for a run without model", () => {
    const old = { ...view, series: [{ ...view.series[0]!, model: "" }] };
    expect(seriesNames(old)[0]).toBe("PANDA, ddp, AMP, 512 px × 2");
  });

  it("fills the sentence template with the names", () => {
    const parts = fillTemplate(view.headline!.template, ["A", "B"]);
    expect(parts.filter((p) => p.name).map((p) => p.text)).toEqual(["A", "B"]);
    expect(parts.map((p) => p.text).join("")).toBe("A leads on validation QWK by 0.020 over B. No paired test predictions to tell whether the gap is real.");
  });
});

describe("differences against a reference", () => {
  it("subtracts the reference and leaves missing values missing", () => {
    expect(minusReference([0.8, 0.7, null, 0.9], 1)).toEqual([expect.closeTo(0.1), 0, null, expect.closeTo(0.2)]);
    expect(minusReference([0.8, null], 1)).toEqual([null, null]);
  });

  it("finds the series that holds the reference run, also inside a seed group", () => {
    const v = compareView();
    expect(referenceIndex(v, "r2")).toBe(0);
    expect(referenceIndex(v, "r3")).toBe(1);
    expect(referenceIndex(v, "zzz")).toBeNull();
    expect(referenceIndex(v, null)).toBeNull();
  });

  it("subtracts the reference curve epoch by epoch and drops the reference line", () => {
    const set = curvesMinusReference(compareView().curve_sets[0]!, 1);
    expect(set.curves.map((c) => c.series)).toEqual([0]);
    expect(set.curves[0]!.mean).toEqual([expect.closeTo(-0.05), expect.closeTo(0.05), expect.closeTo(0.05)]);
    expect(set.curves[0]!.std).toBeNull();
  });

  it("gives no point where the reference has no epoch", () => {
    const set = compareView().curve_sets[0]!;
    set.curves[1]!.epochs = [1, 2];
    set.curves[1]!.mean = [0.55, 0.65];
    const diff = curvesMinusReference(set, 1);
    expect(diff.curves[0]!.mean[2]).toBeNull();
  });
});

describe("CSV", () => {
  it("quotes what needs it and ends every line in CRLF", () => {
    expect(toCsv(["Run", "Value"], [["a, b", 0.5], ['say "hi"', null]])).toBe('Run,Value\r\n"a, b",0.5\r\n"say ""hi""",\r\n');
  });
});

describe("the table of final values", () => {
  const view = compareView();
  const names = seriesNames(view);

  it("hides the columns every series shares, and the ones nobody has, but keeps the results", () => {
    const keys = (hide: boolean) => visibleColumns(view, hide).map((i) => view.table.columns[i]!.key);
    expect(keys(true)).toEqual(["Run", "Env", "Best val QWK", "Train time", "Model"]);
    expect(keys(false)).toEqual(["Run", "Status", "Env", "Dataset", "Best val QWK", "Train time", "Model", "Batch"]); // no empty Test QWK
  });

  it("writes readable names for the run, model and dataset columns", () => {
    const at = (key: string, row: number) => cellText(view, names, row, view.table.columns.findIndex((c) => c.key === key));
    expect(at("Run", 0)).toBe("ViT-B/16, ddp, AMP, 512 px × 2");
    expect(at("Model", 1)).toBe("Swin-T");
    expect(at("Dataset", 0)).toBe("PANDA");
    expect(at("Best val QWK", 0)).toBe("0.826 ± 0.002");
  });

  it("exports every column that has values, hidden ones included", () => {
    const data = tableData(view, names);
    expect(data.header).toEqual(["Run", "Status", "Env", "Dataset", "Best val QWK", "Train time", "Model", "Batch"]);
    expect(data.rows[1]).toEqual(["Swin-T, AMP, 512 px", "Finished", "verode", "PANDA", "0.806", "52 min", "Swin-T", "16"]);
  });

  it("maps the state label to a tone", () => {
    expect(statusTone("Finished")).toBe("ok");
    expect(statusTone("Failed")).toBe("error");
    expect(statusTone("Whatever")).toBe("neutral");
  });
});
