import { describe, expect, it } from "vitest";
import type { AlertRow, EpochMap } from "./api";
import {
  alertsByEpoch, blockColors, blockMaps, blockSeries, epochAlertList, epochIndex, extremes, largestExcursion,
  narrowHeads, plainOperator, ratioText, sampleOfEpoch, seriesRange, stagesOf, totalBlocks, variesALot,
} from "./insideTour";

// The architecture table of the PANDA ViT-B run of 29/11 (as /architecture returns it).
const TABLE = [
  { Stage: "Patch embedding", Operator: "Conv 16×16, stride 16, 768 channels", "Output shape": "1024 × 768", Blocks: "", Parameters: "590.6 k" },
  { Stage: "Tokens", Operator: "class token, learned position embedding", "Output shape": "1025 × 768", Blocks: "", Parameters: "788.0 k" },
  { Stage: "Transformer encoder", Operator: "12 × (MHA 12 heads + MLP 3072, pre-norm)", "Output shape": "1025 × 768", Blocks: "12", Parameters: "85.05 M" },
  { Stage: "Final norm", Operator: "LayerNorm", "Output shape": "-", Blocks: "", Parameters: "1.5 k" },
  { Stage: "Head", Operator: "Linear 768 → 6", "Output shape": "6", Blocks: "", Parameters: "4.6 k" },
];

function map(partial: Partial<EpochMap>): EpochMap {
  return {
    key: "act_rms", label: "Activation RMS", log: true, unit_range: false, how_to_read: "", change_label: "",
    epochs: [1, 2, 3], layers: ["blocks.0", "blocks.1"], values: [[1, 2, 4], [1, 1, 1]], omitted_layers: [],
    omitted_note: "", change: [], ...partial,
  };
}

function alert(epoch: number | null, level = "warning", code = "grad_spike"): AlertRow {
  return { time: null, level, code, group: "", epoch, batch: null, value: null, threshold: null, message: code };
}

describe("stages of the network", () => {
  it("reads the stages and the repeated blocks off the architecture table", () => {
    const s = stagesOf(TABLE, true);
    expect(s.map((x) => x.name)).toEqual(["Patch embedding", "Tokens", "Transformer encoder", "Final norm", "Head"]);
    expect(s[2]?.blocks).toBe(12);
    expect(totalBlocks(s)).toBe(12);
    expect(new Set(s.map((x) => x.key)).size).toBe(5);
  });

  it("reads the columns by position, whatever language names them", () => {
    const es = TABLE.map((r) => ({ Etapa: r.Stage, Operador: r.Operator, "Forma de salida": r["Output shape"], Bloques: r.Blocks, "Parámetros": r.Parameters }));
    expect(stagesOf(es, true)).toEqual(stagesOf(TABLE, true));
  });

  it("gives no stages for the generic table of modules", () => {
    expect(stagesOf([{ Module: "blocks", Class: "Sequential", Kind: "x", "Output shape": "", Parameters: "1 k" }], false)).toEqual([]);
    expect(stagesOf([], true)).toEqual([]);
  });

  it("writes the arrow of the formal figure as a word", () => {
    expect(plainOperator("Linear 768 → 6", "to")).toBe("Linear 768 to 6");
    expect(plainOperator("Linear 768 → 3072 → 768", "a")).toBe("Linear 768 a 3072 a 768");
  });
});

describe("one row per block", () => {
  it("keeps the blocks of ViT, Swin and ResNet and leaves out the rest", () => {
    const m = map({
      layers: ["cls_token", "patch_embed.proj", "blocks.0", "layers.1.blocks.0", "layer2.1", "layers.1", "head.1"],
      values: [[1], [2], [3], [4], [5], [6], [7]], epochs: [1],
    });
    const s = blockSeries(m);
    expect(s?.names).toEqual(["blocks.0", "layers.1.blocks.0", "layer2.1"]);
    expect(s?.rows).toEqual([[3], [4], [5]]);
    expect(blockSeries(map({ layers: ["norm", "head.1"], values: [[1], [2]] }))).toBeNull();
    expect(blockMaps([m, map({ layers: ["norm"], values: [[1]] })]).length).toBe(1);
  });

  it("colours on the range of the whole run, so a colour means the same at every epoch", () => {
    const s = blockSeries(map({}))!;
    expect(seriesRange(s)).toEqual({ min: 0, max: Math.log10(4) });
    const ramp = ["#000000", "#ffffff"];
    expect(blockColors(s, 0, ramp)).toEqual(["#000000", "#000000"]);
    expect(blockColors(s, 2, ramp)).toEqual(["#ffffff", "#000000"]);
  });

  it("uses 0-1 for unit metrics and leaves cells without a value empty", () => {
    const s = blockSeries(map({ log: false, unit_range: true, values: [[0.5, null, 1], [0, 0.25, null]] }))!;
    expect(seriesRange(s)).toEqual({ min: 0, max: 1 });
    expect(blockColors(s, 1, ["#000000", "#ffffff"])).toEqual([null, "#404040"]);
  });

  it("finds the epoch asked for, else the last one", () => {
    expect(epochIndex([1, 2, 3], 2)).toBe(1);
    expect(epochIndex([1, 2, 3], 9)).toBe(2);
    expect(epochIndex([1, 2, 3], null)).toBe(2);
    expect(epochIndex([], 1)).toBe(0);
  });
});

describe("readings", () => {
  it("finds the furthest point a block reached, not only where it ended", () => {
    // The PANDA ViT-B run: block 12 went from 2.08 to 7.13 at epoch 4 and came back to 1.83.
    const s = blockSeries(map({ epochs: [1, 2, 3, 4, 5], values: [[2.08, 5.98, 6.95, 7.13, 1.83], [1, 1.1, 1.2, 1.3, 1.4]] }))!;
    expect(largestExcursion(s, 4)).toMatchObject({ block: 0, first: 2.08, peak: 7.13, peakEpoch: 4, now: 1.83, nowEpoch: 5 });
    expect(largestExcursion(s, 4)?.factor).toBeCloseTo(7.13 / 2.08);
    expect(largestExcursion(s, 0)).toBeNull();
  });

  it("gives a difference for linear metrics", () => {
    const s = blockSeries(map({ log: false, values: [[0.5, 0.4, 0.45], [0.2, 0.6, 0.9]] }))!;
    const g = largestExcursion(s, 2)!;
    expect(g.block).toBe(1);
    expect(g.factor).toBeNull();
    expect(g.delta).toBeCloseTo(0.7);
  });

  it("says a ratio as grew, shrank or held", () => {
    const f = (v: number) => v.toFixed(1);
    expect(ratioText(3.4, f)).toBe("× 3.4");
    expect(ratioText(0.5, f)).toBe("÷ 2.0");
    expect(ratioText(1.001, f)).toBe("≈ 1");
  });

  it("finds the lowest and highest block at an epoch", () => {
    const s = blockSeries(map({ values: [[3, 1], [2, null]], epochs: [1, 2] }))!;
    expect(extremes(s, 0)).toEqual({ low: [1, 2], high: [0, 3] });
    expect(extremes(s, 1)).toEqual({ low: [0, 1], high: [0, 1] });
  });

  it("marks a block that spans more than twice its smallest value", () => {
    expect(variesALot([1, 1.5, 1.9])).toBe(false);
    expect(variesALot([1, null, 2.5])).toBe(true);
    expect(variesALot([3])).toBe(false);
  });

  it("lists the narrow heads of a block", () => {
    expect(narrowHeads([0.9, 0.2, null, 0.29, 0.3])).toEqual([1, 3]);
  });

  it("takes the last sample of an epoch, else the last one before it", () => {
    const samples = [{ epoch: 1 }, { epoch: 1 }, { epoch: 3 }];
    expect(sampleOfEpoch(samples, 1)).toBe(1);
    expect(sampleOfEpoch(samples, 2)).toBe(1);
    expect(sampleOfEpoch(samples, 0)).toBeNull();
  });
});

describe("alerts by epoch", () => {
  const alerts = [alert(2), alert(2, "critical", "nan"), alert(3), alert(null), alert(2)];

  it("counts warnings and critical alerts per epoch, with every epoch of the study", () => {
    expect(alertsByEpoch(alerts, [1, 2, 3])).toEqual([
      { epoch: 1, warning: 0, critical: 0 },
      { epoch: 2, warning: 2, critical: 1 },
      { epoch: 3, warning: 1, critical: 0 },
    ]);
  });

  it("groups the alerts of one epoch by code, the critical ones first", () => {
    const list = epochAlertList(alerts, 2);
    expect(list.map((x) => [x.row.code, x.count])).toEqual([["nan", 1], ["grad_spike", 2]]);
    expect(epochAlertList(alerts, 1)).toEqual([]);
  });
});
