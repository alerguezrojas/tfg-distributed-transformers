import { describe, expect, it } from "vitest";
import type { RunDetail } from "./api";
import { detailRows, devicesLabel, fmtEnergy, fmtPlain, precisionLabel } from "./details";
import { runDetail, runRow } from "../test/fixtures";

const SETTINGS: { name: string; value: string }[] = ([
  ["Model", "vit_base_patch16_224.augreg2_in21k_ft_in1k"],
  ["Seed", "42"],
  ["Train and val samples", "7,433 and 1,593"],
  ["model.name", "vit_base_patch16_224.augreg2_in21k_ft_in1k"],
  ["model.img_size", "512"],
  ["model.dropout", "0.1"],
  ["training.batch_size", "16"],
  ["training.lr", "0.0001"],
  ["training.lr_min", "1e-06"],
  ["training.weight_decay", "0.05"],
  ["training.warmup_epochs", "1"],
  ["training.llrd_decay", "0.75"],
  ["training.grad_clip", "1.0"],
  ["training.precision", "amp"],
] as [string, string][]).map(([name, value]) => ({ name, value }));

function full(): RunDetail {
  const d = runDetail();
  return {
    ...d,
    run: runRow({ model: "vit_base_patch16_224.augreg2_in21k_ft_in1k", duration_s: 4980, energy_kwh: 0.1479, epochs_done: 15 }),
    settings: SETTINGS,
    devices: ["Tesla V100-PCIE-32GB"],
    gpus_used: 1,
    curves: d.curves.map((c) => ({ ...c, epoch_time_s: 193 })),
  };
}

const rows = (d: RunDetail) => Object.fromEntries(detailRows(d));

describe("detailRows", () => {
  it("reads the run in plain words", () => {
    expect(rows(full())).toEqual({
      Model: "ViT-B/16 (vit_base_patch16_224.augreg2_in21k_ft_in1k)",
      Input: "512 × 512 px",
      Data: "7,433 train, 1,593 validation",
      "Learning rate": "0.0001 to 0.000001, warm-up 1 epoch, layer decay 0.75",
      "Batch and precision": "16, mixed precision (AMP)",
      Regularisation: "Weight decay 0.05, dropout 0.1, gradient clip 1.0",
      Hardware: "Tesla V100-PCIE-32GB",
      Duration: "1 h 23 min, about 332 s per epoch, everything included",
      "GPU energy": "147.9 Wh",
      "Best epoch": "3, selected by validation AUC",
      Seed: "42",
    });
  });

  it("leaves out what the run did not record, never inventing it", () => {
    const bare: RunDetail = {
      ...runDetail(),
      run: runRow({ model: "", precision: "", duration_s: null }),
      settings: [{ name: "lr", value: "0.0001" }],
    };
    const r = rows(bare);
    expect(Object.keys(r)).toEqual(["Learning rate", "Best epoch"]);
    expect(r["Learning rate"]).toBe("0.0001");
  });

  it("falls back to the log's own keys for the oldest runs", () => {
    const old: RunDetail = {
      ...runDetail(),
      run: runRow({ precision: "" }),
      settings: [
        { name: "lr", value: "0.0001" },
        { name: "batch", value: "16/GPU (global=16)" },
        { name: "precision", value: "fp32" },
      ],
    };
    expect(rows(old)["Batch and precision"]).toBe("16/GPU (global=16), full precision (FP32)");
  });

  it("shows the model input, not the size of the source files", () => {
    const derma: RunDetail = { ...runDetail(), settings: [{ name: "data.size", value: "28" }] };
    expect(rows(derma).Input).toBeUndefined();
  });

  it("gives the batch per GPU, and the total, when DDP spreads it", () => {
    const ddp: RunDetail = {
      ...runDetail(),
      run: runRow({ mode: "ddp", precision: "amp" }),
      devices: ["Tesla T4", "Tesla T4"],
      gpus_used: 2,
      settings: [{ name: "training.batch_size", value: "8" }],
    };
    expect(rows(ddp)["Batch and precision"]).toBe("8 per GPU (16 in all), mixed precision (AMP)");
  });

  it("shows the commit, and uncommitted changes only when the run says so", () => {
    expect(rows({ ...full(), git_commit: "abc1234", git_dirty: false }).Code).toBe("abc1234");
    expect(rows({ ...full(), git_commit: "abc1234", git_dirty: true }).Code).toBe("abc1234, with uncommitted changes");
    expect(rows({ ...full(), git_commit: "abc1234", git_dirty: null }).Code).toBe("abc1234"); // older run
    expect(rows(full()).Code).toBeUndefined();
  });

  it("tells the GPUs the run used from the ones rank 0 could see", () => {
    const hw = (devices: string[], used: number | null) => rows({ ...full(), devices, gpus_used: used }).Hardware;
    const two = ["Tesla T4", "Tesla T4"];
    expect(hw(two, 2)).toBe("2 × Tesla T4");
    expect(hw(two, 1)).toBe("1 of the visible GPUs (2 × Tesla T4)");
    expect(hw(["Tesla T4"], 4)).toBe("4 GPUs used, rank 0 sees Tesla T4");
    expect(hw(two, null)).toBe("2 × Tesla T4 (visible GPUs)");
  });

  it("does not split the batch per GPU when the strategy splits the model", () => {
    for (const mode of ["model_parallel", "pipeline"]) {
      const d: RunDetail = {
        ...runDetail(),
        run: runRow({ mode, precision: "amp" }),
        devices: ["Tesla T4", "Tesla T4"],
        gpus_used: 2,
        settings: [{ name: "training.batch_size", value: "16" }],
      };
      expect(rows(d)["Batch and precision"]).toBe("16, mixed precision (AMP)");
    }
  });

  it("does not claim a warm-up of zero epochs", () => {
    const d = { ...full(), settings: [...SETTINGS.filter((s) => s.name !== "training.warmup_epochs"), { name: "training.warmup_epochs", value: "0" }] };
    expect(rows(d)["Learning rate"]).toBe("0.0001 to 0.000001, layer decay 0.75");
  });
});

describe("helpers", () => {
  it("writes small numbers without an exponent", () => {
    expect(fmtPlain("1e-06")).toBe("0.000001");
    expect(fmtPlain("0.05")).toBe("0.05");
    expect(fmtPlain("cosine")).toBe("cosine");
  });
  it("labels the precision and counts identical devices", () => {
    expect(precisionLabel("amp")).toBe("mixed precision (AMP)");
    expect(precisionLabel("tf32")).toBe("tf32");
    expect(devicesLabel(["Tesla T4", "Tesla T4"])).toBe("2 × Tesla T4");
    expect(devicesLabel(["A", "B"])).toBe("A, B");
    expect(devicesLabel([])).toBe("");
  });
  it("formats the energy", () => {
    expect(fmtEnergy(0.1479)).toBe("147.9 Wh");
  });
});
