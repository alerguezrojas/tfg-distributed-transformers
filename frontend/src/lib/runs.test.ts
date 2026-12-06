import { describe, expect, it } from "vitest";
import { runRow } from "../test/fixtures";
import { distinct, filterRuns, mixedMetrics, NO_FILTER, runProgress, runningRuns, sortRuns, splitTitle } from "./runs";

const a = runRow({ id: "a", model: "resnet50", dataset: "panda", best_val: 0.8, started_at: "2026-11-01T10:00:00" });
const b = runRow({ id: "b", model: "vit_tiny", dataset: "medmnist_breast", best_val: 0.9, started_at: "2026-11-02T10:00:00" });
const c = runRow({ id: "c", model: "vit_small", dataset: "panda", best_val: null, state: "failed", started_at: "2026-11-03T10:00:00" });

describe("filterRuns", () => {
  it("matches every word of the text", () => {
    expect(filterRuns([a, b, c], { ...NO_FILTER, text: "resnet panda" }).map((r) => r.id)).toEqual(["a"]);
  });
  it("finds a run by its readable name as well as by its id", () => {
    expect(filterRuns([a, b, c], { ...NO_FILTER, text: "ResNet-50" }).map((r) => r.id)).toEqual(["a"]);
    expect(filterRuns([a, b, c], { ...NO_FILTER, text: "breastmnist" }).map((r) => r.id)).toEqual(["b"]);
    expect(filterRuns([a, b, c], { ...NO_FILTER, text: "medmnist_breast" }).map((r) => r.id)).toEqual(["b"]);
  });
  it("combines the dataset and state selectors", () => {
    expect(filterRuns([a, b, c], { ...NO_FILTER, dataset: "panda" }).map((r) => r.id)).toEqual(["a", "c"]);
    expect(filterRuns([a, b, c], { ...NO_FILTER, dataset: "panda", state: "failed" }).map((r) => r.id)).toEqual(["c"]);
  });
});

describe("sortRuns", () => {
  it("sorts by date, newest first", () => {
    expect(sortRuns([a, b, c], "started_at", "desc").map((r) => r.id)).toEqual(["c", "b", "a"]);
  });
  it("puts missing values last in both directions", () => {
    expect(sortRuns([a, b, c], "best_val", "desc").map((r) => r.id)).toEqual(["b", "a", "c"]);
    expect(sortRuns([a, b, c], "best_val", "asc").map((r) => r.id)).toEqual(["a", "b", "c"]);
  });
  it("does not mutate its input", () => {
    const input = [a, b, c];
    sortRuns(input, "started_at", "desc");
    expect(input.map((r) => r.id)).toEqual(["a", "b", "c"]);
  });
});

describe("sorting by a metric column", () => {
  const qwk = runRow({ id: "q", metric_name: "QWK", best_val: 0.82, test: 0.8 });
  const auc = runRow({ id: "u", metric_name: "AUC", best_val: 0.97, test: 0.96 });
  const f1 = runRow({ id: "f", metric_name: "F1", best_val: 0.55, test: null });
  it("sorts within each metric instead of mixing QWK, AUC and F1", () => {
    expect(sortRuns([qwk, auc, f1], "best_val", "desc").map((r) => r.id)).toEqual(["u", "f", "q"]);
    const two = runRow({ id: "q2", metric_name: "QWK", best_val: 0.9 });
    expect(sortRuns([qwk, auc, two], "best_val", "desc").map((r) => r.id)).toEqual(["u", "q2", "q"]);
  });
  it("names the metrics that would be mixed, only for the metric columns", () => {
    expect(mixedMetrics([qwk, auc, f1], "best_val")).toEqual(["AUC", "F1", "QWK"]);
    expect(mixedMetrics([qwk, auc, f1], "test")).toEqual(["AUC", "QWK"]);
    expect(mixedMetrics([qwk, auc, f1], "duration_s")).toEqual([]);
    expect(mixedMetrics([qwk], "best_val")).toEqual([]);
  });
});

describe("splitTitle", () => {
  it("separates the name from the details and drops the date", () => {
    expect(splitTitle("vit_base, AMP, 512 px (1 Dec 10:00)")).toEqual({ name: "vit_base", details: "AMP, 512 px" });
    expect(splitTitle("resnet50 (1 Dec)")).toEqual({ name: "resnet50", details: "" });
    expect(splitTitle("plain")).toEqual({ name: "plain", details: "" });
  });
});

describe("distinct", () => {
  it("lists each value once, sorted", () => {
    expect(distinct([a, b, c], (r) => r.dataset)).toEqual(["medmnist_breast", "panda"]);
  });
});

describe("runningRuns and runProgress", () => {
  const live = runRow({ id: "l", state: "running", epochs_done: 3, planned_epochs: 12, duration_s: 600 });
  it("keeps only the runs that are training", () => {
    expect(runningRuns([a, live, c]).map((r) => r.id)).toEqual(["l"]);
  });
  it("gives the epochs, the time so far and a linear estimate of the whole run", () => {
    expect(runProgress(live)).toEqual({ done: 3, total: 12, fraction: 0.25, elapsed: 600, estimate: 2400 });
  });
  it("invents nothing when the plan or the first epoch is missing", () => {
    const p = runProgress({ ...live, planned_epochs: null, epochs_done: 0, duration_s: null });
    expect(p).toEqual({ done: 0, total: null, fraction: null, elapsed: null, estimate: null });
    expect(runProgress({ ...live, epochs_done: 12 }).estimate).toBeNull();
  });
});
