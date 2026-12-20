import { describe, expect, it } from "vitest";
import { launchOptions, prefillResult } from "../test/launchFixtures";
import { applyPrefill, badNumbers, diffForm, initialForm, jobInterval, newKey, parseFrom, relaunchPath, toBody, toggleGpu, withConfig, withStrategy } from "./launch";

const options = launchOptions();

describe("the form's defaults", () => {
  it("starts on the first config and the first strategy this machine can run", () => {
    const f = initialForm(options);
    expect(f).toMatchObject({ config: "configs/train.yaml", model: "vit_base_patch16_224", epochs: "15", seed: "42", batch: "32", precision: "amp", strategy: "single", gpus: [0] });
  });

  it("follows the config when it changes and forgets what was typed for the old one", () => {
    const f = withConfig({ ...initialForm(options), epochs: "3", overrides: { "training.lr": "0.1" }, nTrain: "100" }, options, "configs/panda.yaml");
    expect(f).toMatchObject({ config: "configs/panda.yaml", model: "vit_small_patch16_224", epochs: "30", seed: "", batch: "16", overrides: {}, nTrain: "" });
  });

  it("takes the GPUs of the strategy and a trace it has", () => {
    const f = withStrategy({ ...initialForm(options), custom: { monitor: false, trace: "deep", layers: [], fn: [], inspect: ["anomalies"] } }, options, "model_parallel");
    expect(f.strategy).toBe("model_parallel");
    expect(f.custom).toMatchObject({ trace: "simple", inspect: [] });
  });

  it("starts on the first strategy when there is no GPU (every one can be estimated)", () => {
    expect(initialForm(launchOptions({ gpus: [], default_gpus: {} })).strategy).toBe("single");
  });
});

describe("toBody", () => {
  it("sends numbers as numbers and empty boxes as null", () => {
    const body = toBody({ ...initialForm(options), epochs: "3", seed: "" }, options);
    expect(body).toMatchObject({ strategy: "single", config: "configs/train.yaml", epochs: 3, seed: null, batch_size: 32, precision: "amp", gpus: [0], micro_batches: null });
  });

  it("drops batch and precision for a strategy that fixes them", () => {
    const body = toBody(withStrategy(initialForm(options), options, "heterogeneous"), options);
    expect(body.batch_size).toBeNull();
    expect(body.precision).toBeNull();
  });

  it("sends the custom logging only when it is custom and skips empty overrides", () => {
    const f = { ...initialForm(options), overrides: { "training.lr": " 0.001 ", "data.num_workers": "" } };
    expect(toBody(f, options).logging).toMatchObject({ preset: "basic" });
    expect(toBody(f, options).overrides).toEqual({ "training.lr": "0.001" });
    const custom = toBody({ ...f, preset: "custom", custom: { monitor: true, trace: "deep", layers: ["plot"], fn: [], inspect: [] } }, options);
    expect(custom.logging).toMatchObject({ preset: "custom", monitor: true, trace: "deep", layers: ["plot"] });
  });

  it("names the GPU to estimate for only when the machine has none", () => {
    expect(toBody(initialForm(options), options).estimate_gpu).toBeNull();
    const none = launchOptions({ gpus: [], default_gpus: {} });
    expect(toBody({ ...initialForm(none), estN: "2" }, none)).toMatchObject({ estimate_gpu: "Tesla T4", estimate_n_gpus: 2 });
  });
});

describe("toggleGpu and badNumbers", () => {
  it("replaces the choice when the strategy takes one GPU and keeps the list sorted otherwise", () => {
    expect(toggleGpu([0], 1, 1)).toEqual([1]);
    expect(toggleGpu([1], 0, null)).toEqual([0, 1]);
    expect(toggleGpu([0, 1], 0, null)).toEqual([1]);
  });

  it("flags what is not a whole number", () => {
    const f = { ...initialForm(options), epochs: "3.5", seed: "-1", batch: "abc", nTrain: "12" };
    expect(badNumbers(f)).toEqual(["epochs", "seed", "batch"]);
  });
});

describe("keys and polling", () => {
  it("makes keys the server accepts, a different one each time", () => {
    const a = newKey();
    expect(a).toMatch(/^[A-Za-z0-9_-]{16,64}$/);
    expect(newKey()).not.toBe(a);
  });

  it("polls a job while it runs or has just started, never after it ended", () => {
    const now = 1_800_000_000_000;
    expect(jobInterval("running", 1, now)).toBe(3000);
    expect(jobInterval("unknown", now / 1000 - 10, now)).toBe(3000);
    expect(jobInterval("unknown", now / 1000 - 500, now)).toBe(false);
    expect(jobInterval("finished", now / 1000, now)).toBe(false);
    expect(jobInterval(undefined, undefined, now)).toBe(false);
  });
});

describe("relaunch with changes", () => {
  it("reads ?from= as run or job and nothing else", () => {
    expect(parseFrom("run:01122026_100000")).toEqual({ kind: "run", id: "01122026_100000" });
    expect(parseFrom("job:06122026_100000_ab12")).toEqual({ kind: "job", id: "06122026_100000_ab12" });
    for (const bad of [null, "", "run:", "x:1", "run"]) expect(parseFrom(bad)).toBeNull();
    expect(relaunchPath("run", "a b")).toBe("/launch?from=run:a%20b");
  });

  it("fills the form from the original on top of the defaults", () => {
    const f = applyPrefill(options, prefillResult().form);
    expect(f).toMatchObject({ config: "configs/train.yaml", model: "vit_small_patch16_224", epochs: "10", seed: "7", batch: "16", precision: "bf16", strategy: "single", gpus: [0], preset: "basic", overrides: { "training.lr": "0.002" } });
  });

  it("keeps the default for what the server could not rebuild (config gone, strategy unknown, no GPUs)", () => {
    const f = applyPrefill(options, { ...prefillResult().form, config: "", strategy: "nope", epochs: null, gpus: [] });
    expect(f).toMatchObject({ config: "configs/train.yaml", strategy: "single", epochs: "15", gpus: [0] });
  });

  it("carries custom logging", () => {
    const form = { ...prefillResult().form, logging: { preset: "custom" as const, monitor: true, trace: "deep", layers: ["plot"], fn: ["timing"], inspect: [] } };
    expect(applyPrefill(options, form)).toMatchObject({ preset: "custom", custom: { monitor: true, trace: "deep", layers: ["plot"], fn: ["timing"], inspect: [] } });
  });

  it("lists what changed since the original, field by field", () => {
    const base = applyPrefill(options, prefillResult().form);
    expect(diffForm(base, base)).toEqual([]);
    const now = { ...base, epochs: "20", precision: "amp", seed: "", gpus: [0, 1], overrides: { "training.lr": "0.003" }, preset: "full" as const };
    expect(diffForm(base, now)).toEqual([
      { key: "epochs", from: "10", to: "20" },
      { key: "seed", from: "7", to: "-" },
      { key: "precision", from: "bf16", to: "amp" },
      { key: "gpus", from: "0", to: "0, 1" },
      { key: "preset", from: "basic", to: "full" },
      { key: "overrides", from: "training.lr=0.002", to: "training.lr=0.003" },
    ]);
  });

  it("ignores whitespace and compares custom logging only when both are custom", () => {
    const base = applyPrefill(options, prefillResult().form);
    expect(diffForm(base, { ...base, model: " vit_small_patch16_224 ", epochs: "10 " })).toEqual([]);
    const custom = { ...base, preset: "custom" as const };
    expect(diffForm(custom, { ...custom, custom: { ...custom.custom, layers: ["plot"] } }).map((c) => c.key)).toEqual(["custom"]);
    expect(diffForm(base, { ...base, custom: { ...base.custom, layers: ["plot"] } })).toEqual([]);
  });
});
