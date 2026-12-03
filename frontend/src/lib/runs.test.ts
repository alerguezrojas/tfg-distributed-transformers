import { describe, expect, it } from "vitest";
import { runRow } from "../test/fixtures";
import { distinct, filterRuns, NO_FILTER, sortRuns, splitTitle } from "./runs";

const a = runRow({ id: "a", model: "resnet50", dataset: "panda", best_val: 0.8, started_at: "2026-11-01T10:00:00" });
const b = runRow({ id: "b", model: "vit_tiny", dataset: "medmnist_breast", best_val: 0.9, started_at: "2026-11-02T10:00:00" });
const c = runRow({ id: "c", model: "vit_small", dataset: "panda", best_val: null, state: "failed", started_at: "2026-11-03T10:00:00" });

describe("filterRuns", () => {
  it("matches every word of the text", () => {
    expect(filterRuns([a, b, c], { ...NO_FILTER, text: "resnet panda" }).map((r) => r.id)).toEqual(["a"]);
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
