import { describe, expect, it } from "vitest";
import { runRow } from "../test/fixtures";
import { DEFAULTS, estimate, options, prediction } from "../test/predictorFixtures";
import {
  applyDataset,
  chosenView,
  defaultOn,
  errorSummary,
  fmtError,
  fmtSpan,
  fmtWh,
  gpusWithRuns,
  leadSentence,
  matchingRuns,
  parsePredictor,
  predictorHref,
  predictorSearch,
  resolveParams,
  runsOfGpu,
  trustLine,
} from "./predictor";

describe("the state in the URL", () => {
  it("reads the parameters, the view and the benchmark, and ignores what is not a number", () => {
    const u = parsePredictor(new URLSearchParams("model=resnet50&n_gpus=4&batch=abc&rc=26.5&val=2.5&view=runs&bench=benchmark_1&on=Tesla%20T4"));
    expect(u.params).toEqual({ model: "resnet50", n_gpus: 4, rc: 26.5 });
    expect([u.view, u.bench, u.on]).toEqual(["runs", "benchmark_1", "Tesla T4"]);
  });

  it("falls back to Formulas for a view that does not exist", () => {
    expect(chosenView("nope")).toBe("formulas");
    expect(chosenView(null)).toBe("formulas");
    expect(chosenView("scaling")).toBe("scaling");
  });

  it("fills what the address leaves out with the defaults of the API", () => {
    const p = resolveParams({ gpu: "H100", precision: "amp" }, DEFAULTS);
    expect(p).toMatchObject({ gpu: "H100", precision: "amp", model: DEFAULTS.model, batch: 96, val: null, rc: null });
  });

  it("makes a single run one GPU whatever the address says", () => {
    expect(resolveParams({ strategy: "single", n_gpus: 4 }, DEFAULTS).n_gpus).toBe(1);
  });

  it("writes every parameter so a copied link answers the same question, and round-trips", () => {
    const search = predictorSearch({ ...DEFAULTS, val: 1593, rc: 26 }, { view: "scaling" });
    const back = parsePredictor(new URLSearchParams(search));
    expect(resolveParams(back.params, DEFAULTS)).toEqual({ ...DEFAULTS, val: 1593, rc: 26 });
    expect(back.view).toBe("scaling");
    expect(search).not.toContain("rc=null");
  });

  it("keeps the other parameters of the address and drops the empty ones", () => {
    const prev = new URLSearchParams("theme=dark&val=5&view=runs");
    const search = predictorSearch(DEFAULTS, { view: "formulas", bench: null }, prev);
    expect(search).toContain("theme=dark");
    expect(search).not.toContain("val=");
    expect(search).not.toContain("view=");
  });

  it("gives a run's link to the Predictor", () => {
    expect(predictorHref(DEFAULTS)).toMatch(/^\/predictor\?model=vit_base_patch16_224&gpu=Tesla\+T4&strategy=ddp&n_gpus=2/);
  });

  it("a dataset preset sets the sizes, 'another dataset' leaves them", () => {
    const o = options();
    expect(applyDataset(DEFAULTS, "panda", o)).toMatchObject({ dataset: "panda", train: 7433, val: 1593, num_classes: 6 });
    expect(applyDataset({ ...DEFAULTS, train: 321 }, "custom", o)).toMatchObject({ dataset: "custom", train: 321 });
  });
});

describe("numbers", () => {
  it("writes the signed error with a space before the percent sign", () => {
    expect(fmtError(12.4)).toBe("+12 %");
    expect(fmtError(-3.6)).toBe("-4 %");
    expect(fmtError(0.2)).toBe("0 %");
    expect(fmtError(null)).toBe("-");
  });

  it("picks the unit that reads best", () => {
    expect(fmtSpan(60)).toBe("60 s");
    expect(fmtSpan(120)).toBe("2.0 min");
    expect(fmtSpan(7300)).toBe("2 h 02 min");
    expect(fmtWh(62.9)).toBe("62.9 Wh");
    expect(fmtWh(250)).toBe("250 Wh");
    expect(fmtWh(1250)).toBe("1.25 kWh");
  });
});

describe("the sentences", () => {
  it("states the answer with the numbers of the API", () => {
    expect(leadSentence(estimate(), "ViT-B/16")).toBe("ViT-B/16 on 2 x Tesla T4, ddp: an epoch takes 2.0 min, 15 epochs 30.0 min, with 7.0 GB per GPU and 62.9 Wh.");
  });

  it("says first when it does not fit", () => {
    const text = leadSentence(estimate({ fits: false, vram_gb: 20 }), "ViT-L/16");
    expect(text.startsWith("It does not fit in memory: it needs 20.0 GB per GPU and the GPU has 16 GB. ")).toBe(true);
  });

  it("reads the record of the GPU, or says there is none", () => {
    expect(trustLine(estimate().trust)).toBe("On Tesla T4 the predicted epoch time has been off by a median of 16 % over 50 real runs.");
    expect(trustLine(estimate({}, { n_runs: 1 }).trust)).toContain("over 1 real run.");
    const none = estimate({}, { median_abs_pct: null, n_runs: 0, sentence: "No real run on Tesla T4 has the data the predictor needs." }).trust;
    expect(trustLine(none)).toBe("No real run on Tesla T4 has the data the predictor needs.");
    expect(trustLine(estimate({}, { running: true, done: 10, total: 186 }).trust)).toContain("Still checking the other runs (10 of 186).");
  });
});

describe("the real runs with this configuration", () => {
  const rows = [
    runRow({ id: "a", model: "vit_base_patch16_224.augreg2", mode: "ddp", precision: "fp32", started_at: "2026-11-01T10:00:00" }),
    runRow({ id: "b", model: "vit_base_patch16_224", mode: "ddp", precision: "fp32", started_at: "2026-11-02T10:00:00" }),
    runRow({ id: "c", model: "vit_base_patch16_224", mode: "single", precision: "fp32" }),
    runRow({ id: "d", model: "vit_base_patch16_224", mode: "ddp", precision: "amp" }),
    runRow({ id: "e", model: "vit_base_patch16_224", mode: "ddp", precision: "fp32" }),
  ];
  const preds = [
    prediction("a"),
    prediction("b"),
    prediction("c", { n_gpus: 1, batch_per_gpu: 96 }),
    prediction("d"),
    prediction("e", { gpu: "Tesla V100" }),
  ];

  it("matches model, strategy, precision, GPU, GPU count, resolution and per-GPU batch, newest first", () => {
    expect(matchingRuns(rows, preds, DEFAULTS).map((r) => r.id)).toEqual(["b", "a"]);
  });

  it("splits the global batch of a data-parallel run, and not of a single one", () => {
    expect(matchingRuns(rows, preds, { ...DEFAULTS, strategy: "single", n_gpus: 1, batch: 96 }).map((r) => r.id)).toEqual(["c"]);
    expect(matchingRuns(rows, preds, { ...DEFAULTS, batch: 64 })).toEqual([]);
  });

  it("knows a heterogeneous run as ddp_hetero", () => {
    const hetero = [runRow({ id: "h", model: "vit_base_patch16_224", mode: "ddp_hetero", precision: "fp32" })];
    expect(matchingRuns(hetero, [prediction("h")], { ...DEFAULTS, strategy: "heterogeneous" }).map((r) => r.id)).toEqual(["h"]);
  });
});

describe("the error of the runs", () => {
  const rs = [prediction("1", { error_pct: 10 }), prediction("2", { error_pct: -30 }), prediction("3", { error_pct: 50 }), prediction("4", { error_pct: null, predicted_s: null }), prediction("5", { gpu: "Tesla V100", error_pct: 5 })];

  it("takes the median of the absolute errors, the share within 20 % and the bias", () => {
    const s = errorSummary(rs.filter((r) => r.gpu === "Tesla T4"))!;
    expect(s.n).toBe(3);
    expect(s.median).toBe(30);
    expect(s.within).toBeCloseTo(1 / 3);
    expect(s.bias).toBeCloseTo(10);
    expect(errorSummary([])).toBeNull();
  });

  it("starts on the form's GPU when some run measured on it, on all of them if not", () => {
    expect(defaultOn(rs, "Tesla T4")).toBe("Tesla T4");
    expect(defaultOn(rs, "H100")).toBe("all");
    expect(gpusWithRuns(rs)).toEqual(["Tesla T4", "Tesla V100"]);
  });

  it("lists the largest errors first and the runs without an error last", () => {
    expect(runsOfGpu(rs, "Tesla T4").map((r) => r.run_id)).toEqual(["3", "2", "1", "4"]);
    expect(runsOfGpu(rs, "all")).toHaveLength(5);
  });
});
